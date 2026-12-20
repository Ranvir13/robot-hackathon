"""Local-only MuJoCo scene for stacking. No RUA client, credentials or network.

Read the joint axes, link transforms and visual meshes from the local RUA
checkout. Robot links follow prescribed poses. Only the cups and the table
have physical contacts. Dimensions in mm unless explicitly converted to m.
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'rua-docs/robots/so101'
HEIGHT, TOP, BASE, PAIR = 50., 35., 29., 66.
STEP = PAIR - HEIGHT
FACETS = 24
SPOTS = 'LMR'


def fmt(a):
    return ' '.join(f'{x:.10g}' for x in a)


def urdf_path():
    for folder in (MODEL, MODEL / 'model'):
        path = folder / 'robot-soft-gripper-camera.urdf'
        if path.exists():
            return path
    raise FileNotFoundError('Expected RUA SO-101 soft-gripper URDF in rua-docs/robots/so101')


def origin(node):
    xyz = node.find('origin')
    if xyz is None:
        return {}
    return dict(pos=xyz.get('xyz', '0 0 0'), euler=xyz.get('rpy', '0 0 0'))


def arm(world, assets, visuals):
    path = urdf_path()
    robot = ET.parse(path)
    meshes = set()

    def link(parent, name, joint=None):
        body = ET.SubElement(parent, 'body', name=name, **(origin(joint) if joint is not None else {}))
        if joint is not None and joint.get('type') == 'revolute':
            body.set('gravcomp', '1')
            ET.SubElement(body, 'joint', name=joint.get('name'), type='hinge',
                          axis=joint.find('axis').get('xyz'))
            # Joint positions are prescribed and are never integrated as a servo model.
            ET.SubElement(body, 'inertial', pos='0 0 0', mass='0.1', diaginertia='.001 .001 .001')
        if visuals:
            for visual in robot.findall(f"./link[@name='{name}']/visual"):
                geom = visual.find('geometry')[0]
                params = dict(contype='0', conaffinity='0', **origin(visual))
                if geom.tag == 'mesh':
                    asset = geom.get('filename')
                    key = Path(asset).stem
                    if key not in meshes:
                        ET.SubElement(assets, 'mesh', name=key, file=str(path.parent / asset))
                        meshes.add(key)
                    params.update(type='mesh', mesh=key)
                    light = key in ('body', 'moving_carrier', 'fixed_finger', 'moving_finger',
                                    'upper_arm_so101_v1', 'under_arm_so101_v1')
                    params['rgba'] = '.86 .87 .88 1' if light else '.09 .12 .16 1'
                else:
                    params.update(type='box', rgba='.08 .25 .23 1',
                                  size=fmt(np.fromstring(geom.get('size'), sep=' ')/2))
                ET.SubElement(body, 'geom', **params)
        for j in robot.findall('./joint'):
            if j.find('parent').get('link') == name:
                link(body, j.find('child').get('link'), j)

    link(world, 'base_link')


def scene(visuals=False):
    xml = ET.Element('mujoco', model='Three paper cups')
    ET.SubElement(xml, 'compiler', angle='radian', eulerseq='XYZ')
    ET.SubElement(xml, 'option', timestep='.0005', cone='elliptic', iterations='35',
                  impratio='4', gravity='0 0 -9.81')
    visual = ET.SubElement(xml, 'visual')
    ET.SubElement(visual, 'global', offwidth='960', offheight='600', fovy='33')
    ET.SubElement(visual, 'map', znear='.005', shadowclip='1.4')
    ET.SubElement(visual, 'headlight', ambient='.38 .38 .38', diffuse='.55 .55 .55')
    assets = ET.SubElement(xml, 'asset')
    world = ET.SubElement(xml, 'worldbody')
    ET.SubElement(world, 'light', pos='.35 -.25 .8', dir='-.25 .3 -1', type='directional',
                  diffuse='.68 .66 .63', specular='.15 .15 .15')
    ET.SubElement(world, 'geom', type='plane', size='0 0 .05', rgba='.22 .28 .34 1',
                  friction='.55 .002 .0001', solref='.003 1')
    arm(world, assets, visuals)
    # Closed convex wedges around a hollow core. Effective inward rim thickness
    # reproduces the measured nesting increment for the given taper.
    slope = (TOP-BASE)/HEIGHT
    for band, lo, hi, thick in [('wall', 0, HEIGHT-5, .55), ('tape', HEIGHT-5, HEIGHT, STEP*slope)]:
        vertices = []
        for z in (lo, hi):
            for angle in (-math.pi/FACETS, math.pi/FACETS):
                for r in (BASE + slope*z, BASE + slope*z - thick):
                    vertices.extend([r*math.cos(angle), r*math.sin(angle), z])
        ET.SubElement(assets, 'mesh', name=band, vertex=fmt(np.array(vertices)*.001))
    for spot in SPOTS:
        body = ET.SubElement(world, 'body', name=spot)
        ET.SubElement(body, 'freejoint', name=f'cup_{spot}')
        # Assumed 5 g. Inertia approximates a thin hollow frustum.
        ET.SubElement(body, 'inertial', pos='0 0 .023', mass='.005',
                      diaginertia='3.6e-6 3.6e-6 5e-6')
        contact = dict(friction='.35 .0005 .00005', solref='.002 1', solimp='.96 .995 .0005')
        ET.SubElement(body, 'geom', type='cylinder', size=fmt([(BASE-.5)*.001, .0004]),
                      pos='0 0 .0004', rgba='.93 .91 .86 1', **contact)
        for i in range(FACETS):
            for band, colour in [('wall', '.94 .92 .88 1'), ('tape', '1 .67 .01 1')]:
                ET.SubElement(body, 'geom', type='mesh', mesh=band, rgba=colour,
                              euler=fmt([0, 0, math.tau*i/FACETS]), **contact)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
