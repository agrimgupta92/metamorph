import itertools

import mujoco
from lxml import etree


_MUJOCO_OBJECT_TYPES = {
    "joint": mujoco.mjtObj.mjOBJ_JOINT,
    "site": mujoco.mjtObj.mjOBJ_SITE,
    "geom": mujoco.mjtObj.mjOBJ_GEOM,
    "body": mujoco.mjtObj.mjOBJ_BODY,
    "sensor": mujoco.mjtObj.mjOBJ_SENSOR,
}

_ELEMENT_COUNTS = {
    "joint": "njnt",
    "site": "nsite",
    "geom": "ngeom",
    "body": "nbody",
    "sensor": "nsensor",
}

def mjmodel_from_etree(root):
    """Return MjModel from etree root."""
    model_string = etree.tostring(root, encoding="unicode", pretty_print=True)
    return mujoco.MjModel.from_xml_string(model_string)


def joint_qpos_idxs(model, joint_name):
    """Gets indexes for the specified joint's qpos values."""
    joint_id = mujoco.mj_name2id(model, _MUJOCO_OBJECT_TYPES["joint"]
    , joint_name)
    addr = model.jnt_qposadr[joint_id]
    joint_type = model.jnt_type[joint_id]
    sizes = {
        mujoco.mjtJoint.mjJNT_FREE: 7,
        mujoco.mjtJoint.mjJNT_BALL: 4,
        mujoco.mjtJoint.mjJNT_SLIDE: 1,
        mujoco.mjtJoint.mjJNT_HINGE: 1,
    }
    size = sizes[joint_type]
    return list(range(addr, addr + size))


def qpos_idxs_from_joint_prefix(model, prefix):
    """Gets indexes for the qpos values of all joints matching the prefix."""
    qpos_idxs_list = [
        joint_qpos_idxs(model, name)
        for name in names_from_prefixes(model, [prefix], "joint")
    ]
    return list(itertools.chain.from_iterable(qpos_idxs_list))


def qpos_idxs_for_agent(model):
    """Gets indexes for the qpos values of all agent joints."""
    agent_joints = names_from_prefixes(model, ["root", "torso", "limb"], "joint")
    qpos_idxs_list = [joint_qpos_idxs(model, name) for name in agent_joints]
    return list(itertools.chain.from_iterable(qpos_idxs_list))


def joint_qvel_idxs(model, joint_name):
    """Gets indexes for the specified joint's qvel values."""
    joint_id = mujoco.mj_name2id(model, _MUJOCO_OBJECT_TYPES["joint"], joint_name)
    addr = model.jnt_dofadr[joint_id]
    joint_type = model.jnt_type[joint_id]
    sizes = {
        mujoco.mjtJoint.mjJNT_FREE: 6,
        mujoco.mjtJoint.mjJNT_BALL: 3,
        mujoco.mjtJoint.mjJNT_SLIDE: 1,
        mujoco.mjtJoint.mjJNT_HINGE: 1,
    }
    size = sizes[joint_type]
    return list(range(addr, addr + size))


def qvel_idxs_from_joint_prefix(model, prefix):
    """Gets indexes for the qvel values of all joints matching the prefix."""
    qvel_idxs_list = [
        joint_qvel_idxs(model, name)
        for name in names_from_prefixes(model, [prefix], "joint")
    ]
    return list(itertools.chain.from_iterable(qvel_idxs_list))


def qvel_idxs_for_agent(model):
    """Gets indexes for the qvel values of all agent joints."""
    agent_joints = names_from_prefixes(model, ["root", "torso", "limb"], "joint")
    qvel_idxs_list = [joint_qvel_idxs(model, name) for name in agent_joints]
    return list(itertools.chain.from_iterable(qvel_idxs_list))


def geom_idxs_for_agent(model):
    """Gets indexes for agent geoms."""
    agent_geoms = names_from_prefixes(model, ["torso", "limb"], "geom")
    return [mujoco.mj_name2id(model, _MUJOCO_OBJECT_TYPES["geom"], geom_name) for geom_name in agent_geoms]


def body_idxs_for_agent(model):
    """Gets indexes for agent body."""
    agent_bodies = names_from_prefixes(model, ["torso", "limb"], "body")
    return [mujoco.mj_name2id(model, _MUJOCO_OBJECT_TYPES["body"], body_name) for body_name in agent_bodies]


def names_from_prefixes(model, prefixes, elem_type):
    """Get all names of elem_type elems which match any of the prefixes."""
    obj_type = _MUJOCO_OBJECT_TYPES[elem_type]
    count = getattr(model, _ELEMENT_COUNTS[elem_type])
    matches = []
    for idx in range(count):
        name = mujoco.mj_id2name(model, obj_type, idx)
        if any(name.startswith(prefix) for prefix in prefixes):
            matches.append(name)
    return matches


def get_active_contacts(model, data):
    contacts = data.contact[:data.ncon]
    contact_geoms = [
        tuple(
            sorted(
                (
                    mujoco.mj_id2name(model, _MUJOCO_OBJECT_TYPES["geom"], contact.geom1),
                    mujoco.mj_id2name(model, _MUJOCO_OBJECT_TYPES["geom"], contact.geom2),
                )
            )
        )
        for contact in contacts
    ]
    return sorted(list(set(contact_geoms)))
