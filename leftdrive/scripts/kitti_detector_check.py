#!/usr/bin/env python3
"""Check the detector on the left RGB image of three KITTI Raw sequences."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/leftdrive_ros"))
from leftdrive_ros.vision import Yolo

BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
DATE="2011_09_26"
DRIVES=("0005","0011","0018")


class ZipRanges:
    """Read ZIP entries via HTTP range requests, without fetching other sensors."""
    def __init__(self,url):
        self.url=url
        with urlopen(Request(url,method="HEAD"),timeout=20) as response:
            self.size=int(response.headers["Content-Length"])
        self.position=0
        self.start=0
        self.buffer=b""

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self,offset,whence=0):
        target=(0,self.position,self.size)[whence]+offset
        if target<0:
            raise OSError("Negative ZIP offset")
        self.position=target
        return target

    def read(self,size=-1):
        end=min(self.size,self.position+size) if size>=0 else self.size
        if self.position>=end:
            return b""
        if not (self.start<=self.position and end<=self.start+len(self.buffer)):
            limit=min(self.size,max(end,self.position+2**20))
            request=Request(self.url,headers={"Range":f"bytes={self.position}-{limit-1}"})
            with urlopen(request,timeout=30) as response:
                if response.status!=206:
                    raise OSError("KITTI server did not honor the ZIP range request")
                self.buffer=response.read()
                self.start=self.position
        result=self.buffer[self.position-self.start:end-self.start]
        self.position=end
        return result


def download_zip(url):
    with urlopen(url,timeout=20) as response:
        return ZipFile(BytesIO(response.read()))


def numeric(path, archive):
    return {key:np.fromstring(value,sep=" ") for line in archive.read(path).decode().splitlines()
            for key,_,value in [line.partition(":")] if key not in ("calib_time", "corner_dist")}


def calibration():
    with download_zip(BASE+f"{DATE}_calib.zip") as archive:
        velo=numeric(f"{DATE}/calib_velo_to_cam.txt",archive)
        cam=numeric(f"{DATE}/calib_cam_to_cam.txt",archive)
    pose=np.eye(4)
    pose[:3,:3]=velo["R"].reshape(3,3)
    pose[:3,3]=velo["T"]
    pose[:3]=cam["R_rect_00"].reshape(3,3)@pose[:3]
    return cam["P_rect_02"].reshape(3,4)@pose


def labels(prefix, projection):
    frames=defaultdict(list)
    with download_zip(f"{BASE}{prefix}/{prefix}_tracklets.zip") as archive:
        root=ET.fromstring(archive.read(archive.namelist()[0]))
    for index,track in enumerate(root.findall("tracklets/item")):
        if track.findtext("objectType") not in ("Car","Van","Truck"):
            continue
        h,w,length=(float(track.findtext(key)) for key in ("h","w","l"))
        template=np.array([(x,y,z) for x in (-length/2,length/2) for y in (-w/2,w/2) for z in (0.,h)])
        start=int(track.findtext("first_frame"))
        for frame,pose in enumerate(track.findall("poses/item"),start):
            x,y,z,yaw=(float(pose.findtext(key)) for key in ("tx","ty","tz","rz"))
            occ=int(pose.findtext("occlusion"))
            if not 8.<=x<=70. or occ not in (0,1) or int(pose.findtext("truncation")) not in (0,1):
                continue
            c,s=math.cos(yaw),math.sin(yaw)
            xyz=template @ np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])+[x,y,z]
            pixels=np.column_stack((xyz,np.ones(len(xyz))))@projection.T
            if min(pixels[:,2])<=0.:
                continue
            uv=pixels[:,:2]/pixels[:,2:]
            frames[frame].append((index,x,occ,np.r_[uv.min(0),uv.max(0)]))
    return frames


def iou(a,b):
    b=np.asarray(b)
    overlap=np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    area_a=np.prod(a[2:]-a[:2])
    area_b=np.prod(b[2:]-b[:2])
    return float(overlap/max(1.,area_a+area_b-overlap))


def scan(stride):
    projection=calibration()
    detector=Yolo(str(ROOT/"assets/yolov8n.pt"),city=True)
    samples=[]
    for drive in DRIVES:
        prefix=f"{DATE}_drive_{drive}"
        frame_truth=labels(prefix,projection)
        archive_url=f"{BASE}{prefix}/{prefix}_sync.zip"
        with ZipFile(ZipRanges(archive_url)) as archive:
            for frame in sorted(frame_truth)[::stride]:
                path=f"{DATE}/{prefix}_sync/image_02/data/{frame:010d}.png"
                frame_bytes=archive.read(path)
                image=cv2.imdecode(np.frombuffer(frame_bytes,dtype=np.uint8),cv2.IMREAD_COLOR)
                h,w=image.shape[:2]
                full=detector.predict_crop(image,0,0,512)
                variants=(full,detector.refine(image,full))
                for track,distance,occlusion,box in frame_truth[frame]:
                    box=np.clip(box,[0,0,0,0],[w,h,w,h])
                    if (box[2:]-box[:2]).min()<8.:
                        continue
                    matches=[any(iou(box,det["box"])>=.5 for det in variant) for variant in variants]
                    samples.append(dict(drive=drive,frame=frame,track=track,distance_m=distance,
                                        occlusion=occlusion,full=matches[0],with_crop=matches[1]))
        print(f"KITTI drive {drive} scored",flush=True)
    return samples


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--stride",type=int,default=4)
    args=parser.parse_args()
    if args.stride<1:
        parser.error("stride must be positive")
    scores=scan(args.stride)
    summary={}
    for near,far in ((8,20),(20,40),(40,70.1)):
        for occ in (0,1):
            band=[r for r in scores if near<=r["distance_m"]<far and r["occlusion"]==occ]
            summary[f"{near}-{far}m occlusion={occ}"]=dict(total=len(band),full=sum(r["full"] for r in band),
                                                         with_crop=sum(r["with_crop"] for r in band))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(dataset="KITTI Raw",camera="image_02",drives=DRIVES,
                                           stride=args.stride,bands=summary,samples=scores),indent=2)+"\n")
    print(json.dumps(summary,indent=2))
