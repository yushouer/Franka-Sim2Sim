"""Replay an actual paired MuJoCo rollout; no dynamics are simulated here."""
import argparse
import shutil
import subprocess
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
MODELS=['reach_opt_v2','reach_dr_v1']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scenario',default='combined_hard')
    p.add_argument('--case',type=int,default=None,help='Default: first repaired paired case (illustrative, not representative)')
    p.add_argument('--out',default='docs/media/combined_hard_comparison.mp4')
    args=p.parse_args()
    if not shutil.which('ffmpeg'): raise SystemExit('ffmpeg not found; install it or use an existing binary in PATH.')
    cases=[np.load(ROOT/'results'/m/'isaaclab_test2028/test_cases.npz') for m in MODELS]
    runs=[np.load(ROOT/'results'/m/'robustness2028'/args.scenario/'trajectories.npz') for m in MODELS]
    for key in ['initial_joint_pos','initial_joint_vel','target_pose_b','joint_names']:
        np.testing.assert_array_equal(cases[0][key],cases[1][key])
    np.testing.assert_array_equal(runs[0]['case_ids'],runs[1]['case_ids'])
    repaired=np.flatnonzero(~runs[0]['success'].astype(bool) & runs[1]['success'].astype(bool))
    if args.case is None:
        if not len(repaired): raise SystemExit('No repaired case; specify --case explicitly.')
        i=int(repaired[0])
    else:
        where=np.flatnonzero(runs[0]['case_ids']==args.case)
        if len(where)!=1: raise SystemExit('Unknown case ID')
        i=int(where[0])
    case_id=int(runs[0]['case_ids'][i]); print('Replaying case',case_id,'(illustrative paired trajectory)')
    target=cases[0]['target_pose_b'][case_id,:3]
    scene=ROOT/'assets/mjcf/mujoco_menagerie/franka_emika_panda/scene.xml'
    # Original geometry is sufficient for rendering the saved joint poses; no mj_step.
    model=mujoco.MjModel.from_xml_path(str(scene))
    data=mujoco.MjData(model)
    names=[str(x).removeprefix('panda_') for x in cases[0]['joint_names']]
    ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names]); assert np.all(ids>=0)
    qids=model.jnt_qposadr[ids]
    base_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'link0')
    assert base_id>=0
    W,H=640,480; band=74; total_h=H+band
    model.vis.global_.offwidth=max(W,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(H,model.vis.global_.offheight)
    cam=mujoco.MjvCamera(); mujoco.mjv_defaultCamera(cam)
    cam.type=mujoco.mjtCamera.mjCAMERA_FREE; cam.lookat[:]=[.28,0,.35]; cam.distance=1.65; cam.azimuth=125; cam.elevation=-20
    renderer=mujoco.Renderer(model,height=H,width=W)
    out=ROOT/args.out; out.parent.mkdir(parents=True,exist_ok=True)
    fps=round(1/float(cases[0]['control_dt'])); steps=runs[0]['joint_pos'].shape[1]
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{2*W}x{total_h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    try:
        for k in range(-1,steps):
            canvas=Image.new('RGB',(2*W,total_h),(245,247,250)); draw=ImageDraw.Draw(canvas)
            for j,run in enumerate(runs):
                data.qpos[qids]=cases[0]['initial_joint_pos'][case_id] if k<0 else run['joint_pos'][i,k]
                data.qvel[:]=0; mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=cam)
                target_world=data.xpos[base_id]+data.xmat[base_id].reshape(3,3)@target
                scn=renderer.scene
                assert scn.ngeom<scn.maxgeom
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.025,0,0]),target_world,np.eye(3).ravel(),np.array([.94,.26,.18,.85],dtype=np.float32))
                scn.ngeom+=1
                canvas.paste(Image.fromarray(renderer.render()),(j*W,band))
                title=['NO ADDITIONAL DR','MASS + INERTIA + PD DR'][j]
                label='initial pose' if k<0 else f"t={(k+1)/fps:.2f}s | pos={100*run['position_error_m'][i,k]:.2f} cm | rot={np.degrees(run['orientation_error_rad'][i,k]):.1f} deg"
                status='SUCCESS' if bool(run['success'][i]) else 'FAILURE'
                draw.text((j*W+12,8),f'{title} | Case {case_id} | {status}',fill=(22,47,67))
                draw.text((j*W+12,28),label,fill=(22,47,67))
                draw.text((j*W+12,49),f'{args.scenario} | red sphere = target | saved rollout replay',fill=(80,87,94))
            proc.stdin.write(canvas.tobytes())
        # Hold the final frame for a second.
        for _ in range(fps): proc.stdin.write(canvas.tobytes())
    finally:
        if proc.stdin: proc.stdin.close()
        ret=proc.wait(); renderer.close()
    if ret: raise RuntimeError(f'ffmpeg exited {ret}')
    print('Saved:',out)
    print('This video depicts a selected repaired case, not aggregate performance.')

if __name__=='__main__': main()
