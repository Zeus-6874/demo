from __future__ import annotations

import json
import os
import time

import numpy as np

import config
import media
import onnx_models
import quality
from ai import aggregate_people_vehicles, seg_process, yolo_process
from gps import build_gps, parse_gps_file, probe_exif_gps
from reconstruction import da3_engine, abot_engine, geometry


def _begin(js, stage, progress):
    if js._stage_start is not None:
        js.times[js.stage] = round(time.time() - js._stage_start, 3)
    js._stage_start = time.time(); js.stage = stage; js.progress = max(js.progress, progress)

def _set(js, progress, stage=None):
    if stage: js.stage = stage
    js.progress = max(js.progress, min(99, int(progress)))

def _end(js):
    if js._stage_start is not None:
        js.times[js.stage] = round(time.time() - js._stage_start, 3)
    js._stage_start = None

def _warn(warnings, text):
    if text not in warnings: warnings.append(text)


def _select_engine(params, nframes):
    requested = params.get("engine", "auto")
    if requested != "auto": return requested
    if nframes >= int(os.environ.get("DF_ABOT_FRAME_THRESHOLD", "180")) and abot_engine.available():
        return "abot-recon"
    if da3_engine.available(): return "da3"
    return "onnx"


def run_pipeline(js, job_dir):
    p = js.params
    mode, requested = p["mode"], p["frames"]
    warnings=[]; frame_objects_all=[]; frame_seg_all=[]
    video_path=os.path.join(job_dir,p["video_file"])

    _begin(js,"decode",1)
    info=media.probe_video(video_path); dur=info["duration_s"]; fps=info["fps"]
    sample_count=max(1,min(config.SAMPLE_CAP,config.SAMPLE_MULT*requested))
    uniq=media.plan_sample(info,sample_count)
    produced=media.extract_frames(video_path,os.path.join(job_dir,"frames"),uniq,config.FRAME_WIDTH)
    times=[round(ui/fps,4) for ui in uniq] if len(produced)==len(uniq) and fps else [round(float(x),4) for x in np.linspace(.01*dur,.99*dur,len(produced))]
    recs=[]; grays=[]; dims=None
    for i in range(len(produced)):
        jpg_abs=os.path.join(job_dir,"frames",f"frame_{i:03d}.jpg")
        gray=media.read_frame_gray_small(jpg_abs,256); grays.append(gray)
        if dims is None: dims=media.frame_size(jpg_abs)
        recs.append({"idx":i,"t":times[i],"src":f"frames/frame_{i:03d}.jpg","jpg_path":jpg_abs,"width":dims[0],"height":dims[1],"quality":0.0,"keep":False,"depth":None,"depth_path":None,"mask":None,"ai":None,"gps":None,"e":None,"n":None,"u":None})
    _set(js,5)

    _begin(js,"preflight",6)
    gps_obj=None; gps_cont=0.0
    if p.get("enable_gps"):
        gps_fix=None; source=None
        if p.get("gps_file"):
            gp=os.path.join(job_dir,"uploads",p["gps_file"])
            with open(gp,"rb") as f: parsed=parse_gps_file(p["gps_file"],f.read())
            if parsed: source,gps_fix=parsed
            else: _warn(warnings,"gps file could not be parsed")
        else:
            exif=probe_exif_gps(video_path)
            if exif: source,gps_fix="exif",[exif]
        if gps_fix:
            built=build_gps(gps_fix,times,source); gps_obj=built["gps"]; gps_cont=built["continuity"]
            for i,g in enumerate(built["interp"]): recs[i].update({"gps":{"lat":g["lat"],"lon":g["lon"],"alt":g["alt"]},"e":g["e"],"n":g["n"],"u":g["u"]})
    if gps_obj is None and p.get("enable_gps"): _warn(warnings,"gps missing; georeferencing unavailable")
    vp_norm,vp_mag=quality.viewpoint_flow(grays)
    if dur<2: _warn(warnings,"very short clip (under 2s) may reduce reconstruction quality")
    _set(js,10)

    _begin(js,"quality",11)
    scores,keep_flags,blur_ratio,coverage=quality.analyze_frames(grays,requested)
    for i,r in enumerate(recs): r["quality"]=round(scores[i],2); r["keep"]=keep_flags[i]
    mq=quality.mission_quality(dur,vp_norm,blur_ratio,coverage,gps_cont)
    if blur_ratio>.5: _warn(warnings,"high motion blur detected across frames")
    if vp_norm<.15: _warn(warnings,"low viewpoint variation detected; volume mode recommended")
    recommendation="hero" if mode=="hero" else ("scan" if mq>=65 else "volume")
    preflight={"mission_quality":mq,"recommendation":recommendation,"warnings":warnings,"checks":{"video_ok":True,"duration_s":round(dur,2),"resolution":f"{info['width']}x{info['height']}","fps":info['fps'],"gps_available":gps_obj is not None,"gps_continuity":round(gps_cont,3),"motion_blur_ratio":round(blur_ratio,3),"viewpoint_variation":round(vp_norm,3),"frame_coverage":round(coverage,3),"viewpoint_flow_mean":round(vp_mag,4)}}
    with open(os.path.join(job_dir,"gps","preflight.json"),"w") as f: json.dump(preflight,f,indent=2)
    _set(js,20)

    _begin(js,"select",21); kept=[r for r in recs if r["keep"]]; _set(js,25)
    if not kept: raise RuntimeError("no usable frames survived quality selection")

    engine=_select_engine(p,len(kept)); pose_data=None
    _begin(js,"depth",26)
    try:
        if engine=="da3":
            result=da3_engine.infer([r["jpg_path"] for r in kept],os.path.join(job_dir,"depth"))
            # DA3 writes results in kept-frame order; expose artifacts by original frame id.
            normalized=[]
            for r,src in zip(kept,result["depth_paths"]):
                dst=os.path.join(job_dir,"depth",f"frame_{r['idx']:03d}.bin")
                if os.path.abspath(src) != os.path.abspath(dst):
                    import shutil; shutil.copy2(src,dst)
                r["depth"]=os.path.relpath(dst,job_dir); r["depth_path"]=dst; normalized.append(dst)
            result["depth_paths"]=normalized
            pose_data=result
        elif engine=="abot-recon":
            result=abot_engine.infer([r["jpg_path"] for r in kept],os.path.join(job_dir,"depth"))
            world=np.asarray(result["world_points"])
            np.save(os.path.join(job_dir,"exports","world_points.npy"),world)
            pose_data=result
            # ABot world points are already reconstructed; create a display cloud later.
            for r in kept: r["depth"]=None; r["depth_path"]=None
        else:
            for ji,r in enumerate(kept):
                rgb=media.read_frame_rgb(r["jpg_path"])
                depth=onnx_models.run_depth(rgb,r["height"],r["width"])
                path=os.path.join(job_dir,"depth",f"frame_{r['idx']:03d}.bin"); depth.astype("<f4").tofile(path); r["depth"]=os.path.relpath(path,job_dir); r["depth_path"]=path
                _set(js,26+(ji+1)/len(kept)*44,"depth")
    except Exception as exc:
        if engine!="onnx":
            _warn(warnings,f"{engine} unavailable; falling back to ONNX depth: {exc}")
            engine="onnx"
            for ji,r in enumerate(kept):
                rgb=media.read_frame_rgb(r["jpg_path"]); depth=onnx_models.run_depth(rgb,r["height"],r["width"])
                path=os.path.join(job_dir,"depth",f"frame_{r['idx']:03d}.bin"); depth.astype("<f4").tofile(path); r["depth"]=os.path.relpath(path,job_dir); r["depth_path"]=path
                _set(js,26+(ji+1)/len(kept)*44,"depth")
    _set(js,70); _end(js)

    ai_chosen=kept[:config.AI_FRAME_CAP] if len(kept)<=config.AI_FRAME_CAP else [kept[int(round(x))] for x in np.linspace(0,len(kept)-1,config.AI_FRAME_CAP)]
    scene={"counts":{"buildings":0,"vehicles":0,"people":0,"vegetation":0,"roads":0},"per_frame":[]} if p.get("enable_ai") else None
    _begin(js,"ai",71)
    for ai_i,r in enumerate(ai_chosen):
        rgb=media.read_frame_rgb(r["jpg_path"]); ai_data={"objects":[]}
        try:
            res=yolo_process(rgb,p.get("enable_mask",True)); ai_data["objects"]=res["objects"]
            frame_objects_all.append(res["objects"])
            if p.get("enable_mask") and res.get("mask") is not None:
                import cv2; maskrel=f"masks/frame_{r['idx']:03d}.png"; cv2.imwrite(os.path.join(job_dir,maskrel),res["mask"]); r["mask"]=maskrel
        except Exception as exc: _warn(warnings,f"yolo failed on frame {r['idx']}: {exc}")
        if p.get("enable_ai"):
            try:
                seg=seg_process(rgb)["seg_counts"]; ai_data["seg_counts"]=seg
                for k in scene["counts"]: scene["counts"][k]=max(scene["counts"][k],seg.get(k,0))
                frame_seg_all.append((r["idx"],seg))
            except Exception as exc: _warn(warnings,f"segformer failed on frame {r['idx']}: {exc}")
        rel=f"ai/frame_{r['idx']:03d}.json"; json.dump(ai_data,open(os.path.join(job_dir,rel),"w"),indent=2); r["ai"]=rel
        _set(js,71+(ai_i+1)/max(1,len(ai_chosen))*9,"ai")
    _set(js,80)

    _begin(js,"reconstruct",81)
    os.makedirs(os.path.join(job_dir,"exports"),exist_ok=True)
    if engine=="abot-recon" and pose_data and pose_data.get("world_points") is not None:
        world=np.asarray(pose_data["world_points"])
        if world.ndim==4: world=world.reshape(-1,world.shape[-1])
        pts=world[:,:3]
        colors=np.tile(np.array([[180,180,180]],dtype=np.uint8),(len(pts),1))
        geometry.write_ply(os.path.join(job_dir,"exports","scan_points.ply"),pts,colors)
    else:
        poses=pose_data.get("camera_poses") if pose_data else None; intr=pose_data.get("intrinsics") if pose_data else None
        pts,colors=geometry.fuse_depth_records([r for r in kept if r["depth_path"]],poses,intr)
        geometry.write_ply(os.path.join(job_dir,"exports","scan_points.ply"),pts,colors)
    mesh=geometry.make_mesh_from_points(pts,colors,os.path.join(job_dir,"exports","model.ply"))
    _set(js,85); _end(js)

    _begin(js,"align",86)
    alignment={"enabled":bool(gps_obj),"coordinate_system":"local ENU","scale_m":1.0,"orientation":"not solved by GPS alone"}
    if gps_obj: alignment["anchor"]=gps_obj["anchor"]
    json.dump(alignment,open(os.path.join(job_dir,"gps","alignment.json"),"w"),indent=2)
    _set(js,90)

    _begin(js,"confidence",91)
    confidence={"mission_quality":mq,"coverage":coverage,"frame_count":len(recs),"kept_frames":len(kept),"engine":engine}
    if pose_data and pose_data.get("confidence") is not None:
        c=np.asarray(pose_data["confidence"]); confidence["mean_model_confidence"]=float(np.nanmean(c))
    _set(js,95); _end(js)

    detections=aggregate_people_vehicles(frame_objects_all) if frame_objects_all else {"people":0,"vehicles":0}
    result={"preflight":preflight,"metrics":{"mission_quality":mq,"coverage":coverage,"blur_ratio":blur_ratio,"kept_frames":len(kept),"total_frames":len(recs),"engine":engine,"ai":detections},"model":{"engine":engine,"point_cloud":"exports/scan_points.ply","mesh":"exports/model.ply" if mesh else None,"gps_alignment":"gps/alignment.json","confidence":confidence},"scene":scene,"frames":[{"id":r["idx"],"t":r["t"],"quality":r["quality"],"keep":r["keep"],"src":r["src"],"depth":r["depth"],"mask":r["mask"],"ai":r["ai"]} for r in recs],"gps":gps_obj,"warnings":warnings}
    json.dump(result,open(os.path.join(job_dir,"exports","model_manifest.json"),"w"),indent=2,default=lambda x:x.tolist() if hasattr(x,"tolist") else x)
    report={"mission_id":js.id,"summary":result["metrics"],"preflight":preflight,"gps":gps_obj,"ai":detections,"warnings":warnings,"artifacts":result["model"]}
    json.dump(report,open(os.path.join(job_dir,"exports","mission_report.json"),"w"),indent=2,default=lambda x:x.tolist() if hasattr(x,"tolist") else x)
    js.result=result
    _set(js,99,"done")
