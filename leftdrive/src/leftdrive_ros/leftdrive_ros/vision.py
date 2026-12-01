"""Camera-side inference and image geometry shared by live and offline runs."""
import importlib.util
import json
import math
import time

import cv2
import numpy as np

from .clearance import crop_bounds
from .geometry import Camera
from .city_map import UPRIGHT_HEIGHT, UPRIGHT_START
from .traffic_signals import signal_candidates


class ProjectOne:
    def __init__(self, root):
        module_path = root / "jetson/infer_jetson.py"
        spec = importlib.util.spec_from_file_location("project_one_original", module_path)
        self.original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.original)
        self.meta = json.loads((root / "outputs/classifier_meta.json").read_text())
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(root / "outputs/classifier.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        if self.meta["classes"] != json.loads((root / "outputs/classes.json").read_text()):
            raise ValueError("Project 1 deployment and training class orders differ.")

    def classify(self, crop):
        meta = self.meta
        batch = self.original.preprocess(crop, meta["image_size"], meta["mean"], meta["std"])
        raw = self.session.run(None, {self.input_name: batch})[0][0]
        probabilities = self.original.softmax(raw)
        i = int(np.argmax(probabilities))
        return meta["classes"][i], float(probabilities[i]), probabilities.tolist()


class Yolo:
    def __init__(self, weights, city=False):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(2)
        self.model = YOLO(str(weights), task="detect")
        self.city=city
        self.frame=0
        self.detect(np.zeros((540,960,3),np.uint8))
        # Ultralytics resets the thread pool during predictor initialization.
        torch.set_num_threads(2)
        cv2.setNumThreads(2)

    def predict_crop(self,image,dx,dy,size=576):
        result = self.model.predict(image, imgsz=size, conf=.15, iou=.60, device="cpu",
                                    classes=[1, 2, 3, 5, 7], verbose=False)[0]
        return [
            {"box": [float(row[0])+dx,float(row[1])+dy,float(row[2])+dx,float(row[3])+dy],
             "confidence": float(row[4]), "label": result.names[int(row[5])]}
            for row in result.boxes.data.cpu().numpy()
        ]

    def detect(self, image):
        near=self.predict_crop(image,0,0,512 if self.city else 576)
        self.frame+=1
        if self.city and self.frame%3!=0:
            return near
        return self.refine(image,near)

    def refine(self, image, near):
        # A second pass restores small-object pixels near the road's vanishing region.
        h,w=image.shape[:2]
        x,y,right,bottom=crop_bounds(w,h)
        center=self.predict_crop(image[y:bottom,x:right],x,y)
        center=[d for d in center if (d["box"][0]>x+2 and d["box"][2]<w-x-2
                                       and d["box"][1]>y+2 and d["box"][3]<bottom-2)]
        merged=near+center
        boxes=[[a,b,c-a,d-b] for a,b,c,d in (entry["box"] for entry in merged)]
        scores=[entry["confidence"] for entry in merged]
        indices=cv2.dnn.NMSBoxes(boxes,scores,.15,.47)
        return [merged[int(i)] for i in np.asarray(indices).flatten()]


class Panoptic:
    """Decode detection, lane and road outputs from the official YOLOPv2 trace."""
    def __init__(self, weights):
        import torch
        self.torch = torch
        torch.set_num_threads(2)
        self.model = torch.jit.load(str(weights), map_location="cpu").float().eval()

    def predict(self, image):
        torch = self.torch
        h, w = image.shape[:2]
        scaled_h = round(h * 640 / w)
        top = (384 - scaled_h) // 2
        rgb = cv2.resize(image, (640, scaled_h))[:, :, ::-1]
        rgb = cv2.copyMakeBorder(rgb, top, 384-scaled_h-top, 0, 0, cv2.BORDER_CONSTANT,
                                 value=(114,114,114))
        data = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])).float()/255
        with torch.inference_mode():
            (heads, anchors), drivable, lane = self.model(data)
            boxes = []
            for head, anchor, stride in zip(heads, anchors, (8,16,32)):
                _, _, ny, nx = head.shape
                grid_y, grid_x = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
                grid = torch.stack((grid_x, grid_y), 2)
                pred = head.reshape(1, 3, 85, ny, nx).permute(0,1,3,4,2).sigmoid()
                xy = (pred[..., :2]*2 - .5 + grid)*stride
                wh = (pred[..., 2:4]*2).square()*anchor
                cls = pred[..., 5:].argmax(dim=-1)
                scores = pred[..., 4]*pred[..., 5:].amax(dim=-1)
                keep = (scores >= .19) & ((cls==1)|(cls==2)|(cls==3)|(cls==5)|(cls==7))
                for p, size, score, label in zip(xy[keep], wh[keep], scores[keep], cls[keep]):
                    x, y = p.tolist()
                    bw, bh = size.tolist()
                    boxes.append(([x-bw/2, y-bh/2, bw, bh], float(score), int(label)))
            output = []
            indices = cv2.dnn.NMSBoxes([b[0] for b in boxes], [b[1] for b in boxes], .19, .6)
            for i in np.asarray(indices).flatten():
                (x,y,bw,bh), confidence, cls = boxes[int(i)]
                scale = w / 640.
                output.append(dict(box=[x*scale,(y-top)*scale,(x+bw)*scale,(y+bh-top)*scale],
                                   confidence=confidence, checkpoint_class_index=cls))
            road = drivable[0].argmax(dim=0).numpy().astype(np.uint8)
            lines = (lane[0,0]>=.5).numpy().astype(np.uint8)
        def unpad(mask):
            mask = cv2.resize(mask, (640,384), interpolation=cv2.INTER_NEAREST)
            return cv2.resize(mask[top:top+scaled_h], (w,h), interpolation=cv2.INTER_NEAREST)
        return output, unpad(road), unpad(lines)


def sign_boxes(image, city=False):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = [
        cv2.inRange(hsv, (0,115,78), (15,255,255)) | cv2.inRange(hsv,(168,115,78),(179,255,255)),
        cv2.inRange(hsv, (13,131,125), (38,255,255)),
    ]
    if city:
        masks.append(cv2.inRange(hsv,(88,115,83),(126,255,255)))
    h, w = image.shape[:2]
    ranked = []
    for i, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if (min(bw,bh) < 10 or max(bw,bh)>190 or not .54 < bw/bh < 1.62
                    or y+bh/2 > h*.67 or cv2.contourArea(contour) < (.29 if city else .38)*bw*bh):
                continue
            pad = math.ceil(max(bw,bh) * (.19 if i==1 else .115))
            box = [max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)]
            ranked.append((bw*bh, box, (x,y,bw,bh), i))
    return sorted(ranked, reverse=True)[:7]


def work_zone_barriers(image, camera):
    """Project the lower edge of a high-visibility work-zone board onto the road."""
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    orange=cv2.inRange(hsv,(5,165,93),(18,255,255))
    contours,_=cv2.findContours(orange,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    detections=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if not (w>=8 and h>=5 and .55<w/h<10. and cv2.contourArea(contour)>.40*w*h):
            continue
        center=camera.ground(x+w*.5,y+h-1,.14)
        if center is None or not (3.5<center[0]<38. and abs(center[1])<17.):
            continue
        top=camera.pixel(center,.74)
        if top is None or not .43*h < y+h-top[1] < 1.95*h:
            continue
        detections.append(dict(box=[x,y,x+w,y+h], label="work-zone barrier",
                               confidence=.88, xy=center.tolist(), kind="barrier"))
    return detections


def sign_position(image, core, color, camera):
    """Estimate signpost base near a size-derived prior, with a face-scale fallback."""
    x, y, w, h = core
    u, v = x+w/2, y+h/2
    apparent = max(w,h)
    colored_diameter = .84 if color==1 else 1.04
    distance = camera.focal * colored_diameter / apparent
    lateral = -(u-(camera.width+1)/2)*distance/camera.focal
    around = np.array([camera.forward+distance*math.cos(camera.pitch), lateral])
    base = camera.pixel(around)
    if base is None:
        return around, None, "size"
    px, py = np.rint(base).astype(int)
    # Validate the post against its local grayscale contrast just below the face.
    length = max(3, int(.23*h))
    anchor = None
    if 5 <= px < image.shape[1]-5 and y+h+length < py < image.shape[0]-5:
        rows = np.arange(max(y+h+1,py-length), min(image.shape[0]-1,py+length)+1)
        hsv = cv2.cvtColor(image[rows[0]:rows[-1]+1,px-4:px+5], cv2.COLOR_BGR2HSV)
        neutral = hsv[:,:,1] < 38
        values = hsv[:,:,2].astype(float)
        center = values[:,3:6].mean(axis=1)
        sides = (values[:,:2].mean(axis=1)+values[:,-2:].mean(axis=1))/2
        valid = neutral[:,3:6].mean(axis=1)>=.66
        sticks = np.flatnonzero(valid & (np.abs(center-sides)>13))
        if len(sticks)>=max(2,len(rows)//4):
            anchor = [int(px), int(rows[sticks[-1]])]
    if anchor:
        projected = camera.ground(*anchor)
        if projected is not None and abs(projected[0]-around[0]) < .25*around[0]:
            return projected, anchor, "post"
    return around, [int(px),int(py)], "size"


def project_vehicles(vehicles, camera):
    for vehicle in vehicles:
        x1,_,x2,y2=vehicle["box"]
        position=camera.ground((x1+x2)/2,min(camera.height-1.,y2))
        vehicle["xy"]=position.tolist() if position is not None else None
    return vehicles


class Vision:
    def __init__(self, project, weights, city=False, signals=False):
        cv2.setNumThreads(2)
        self.city=city
        self.signals=signals
        self.project = ProjectOne(project)
        self.traffic = Yolo(weights,city)
        self.camera = Camera()
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000 if city else cv2.aruco.DICT_5X5_250)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.minMarkerPerimeterRate = .015
        if city:
            parameters.adaptiveThreshWinSizeMax = 43
            parameters.errorCorrectionRate = .72
        self.landmarks = cv2.aruco.ArucoDetector(dictionary, parameters)

    def marker_corners(self, gray):
        corners, ids, _ = self.landmarks.detectMarkers(gray)
        found={int(i):points[0] for i,points in zip(
            [] if ids is None else ids.flatten(),corners)}
        if self.city and len(found)<3:
            # The pavement tags can be only 2 px per cell vertically in the
            # driver view. Rectify the same RGB frame, then project back.
            ground=np.float32([[24,9],[24,-9],[3.5,-9],[3.5,9]])
            source=np.float32([self.camera.pixel(p) for p in ground])
            dest=np.float32([[0,0],[810,0],[810,922],[0,922]])
            transform=cv2.getPerspectiveTransform(source,dest)
            rectified=cv2.warpPerspective(gray,transform,(810,922))
            boxes,numbers,_=self.landmarks.detectMarkers(rectified)
            if numbers is not None:
                inverse=np.linalg.inv(transform)
                for i,box in zip(numbers.flatten(),boxes):
                    found.setdefault(int(i),cv2.perspectiveTransform(box,inverse)[0])
        return found

    def roads(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        markers = []
        for marker, points in self.marker_corners(gray).items():
            image_center=points.mean(axis=0)
            if self.city and marker>=UPRIGHT_START:
                middle=self.camera.ground(*image_center,height=UPRIGHT_HEIGHT)
                if middle is None:
                    continue
            else:
                # The image-space centroid biases a receding pavement square.
                xy=[self.camera.ground(*px) for px in points]
                if any(p is None for p in xy):
                    continue
                middle=np.mean(xy,axis=0)
            if 4.0<middle[0]<28. and abs(middle[1])<17.0:
                markers.append([marker,middle.tolist(),image_center.tolist()])
        hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
        white = cv2.inRange(hls, (0,161,0),(180,255,67))
        # Generate ground samples from ridges, omitting upper-image texture and marker interiors.
        ridges = []
        for v in range(195, image.shape[0]-5, 6):
            row = (white[v]>0).astype(np.int8)
            edges = np.flatnonzero(np.diff(np.r_[0,row,0]))
            for a,b in zip(edges[::2], edges[1::2]):
                if not 2 <= b-a <= 25:
                    continue
                u = (a+b)/2
                if any(abs(m[2][0]-u)<15 and abs(m[2][1]-v)<9 for m in markers):
                    continue
                point = self.camera.ground(u, v)
                if point is not None and 4.0<point[0]<19.0 and abs(point[1])<12:
                    ridges.append(point.tolist())
        return markers,ridges

    def stop_bars(self, image):
        # A road paint bar spans substantially more of the ground plane than a tag.
        hls=cv2.cvtColor(image,cv2.COLOR_BGR2HLS)
        white=cv2.inRange(hls,(0,174,0),(180,255,74))
        white[:185]=0
        white[430:]=0
        edges=cv2.Canny(white,45,100)
        lines=cv2.HoughLinesP(edges,1,np.pi/180,19,minLineLength=27,maxLineGap=4)
        bars=[]
        if lines is None:
            return bars
        for x,y,u,v in lines.reshape(-1,4):
            a,b=self.camera.ground(x,y),self.camera.ground(u,v)
            if a is None or b is None:
                continue
            delta=b-a
            if (4.1<a[0]<20. and 4.1<b[0]<20. and 1.85<np.linalg.norm(delta)<3.75
                    and abs(delta[0])<1.0):
                bars.append([a.tolist(),b.tolist()])
        return bars[:22]

    def process(self, image):
        start = time.perf_counter()
        signs = []
        for _, box, core, color in sign_boxes(image,self.city):
            x1,y1,x2,y2 = box
            label, score, probabilities = self.project.classify(image[y1:y2,x1:x2])
            position, anchor, method = sign_position(image,core,color,self.camera)
            signs.append(dict(box=box, label=label, confidence=score, probs=probabilities,
                              xy=position.tolist(), foot=anchor, range_method=method))
        signs_ms = (time.perf_counter()-start)*1e3
        vehicles = self.traffic.detect(image)
        yolo_ms = (time.perf_counter()-start)*1e3-signs_ms
        project_vehicles(vehicles,self.camera)
        if self.city:
            vehicles.extend(work_zone_barriers(image,self.camera))
        markers, ridges = self.roads(image)
        return dict(signs=signs, vehicles=vehicles, markers=markers, ridges=ridges,
                    traffic_crop=self.city and self.traffic.frame%3==0,
                    lamps=signal_candidates(image) if self.signals else [],
                    stop_bars=self.stop_bars(image) if self.city else [],
                    sign_ms=signs_ms, traffic_ms=yolo_ms,
                    processing_ms=(time.perf_counter()-start)*1e3)
