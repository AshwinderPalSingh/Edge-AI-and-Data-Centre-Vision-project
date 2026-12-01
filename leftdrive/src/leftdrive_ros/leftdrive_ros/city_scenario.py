"""CitySim assets and traffic. Route choice and destination are runtime inputs."""
import json
import math
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from .city_map import RoadMap, UPRIGHT_HEIGHT, UPRIGHT_START, left
from .geometry import nearest, point_at
from .scenario import (GROUND, PAINT, add_car, base_world, box, material_text,
                       panel, pose, put, sign_image, static_link, vehicle)
from .sign_rules import TURN_ALLOWED
from .traffic_signals import LAMP_HEIGHTS, STOP_SETBACK

SCENARIOS = ("city_open", "city_closure", "city_right", "city_bypass", "city_blocked",
             "city_rover", "city_recovery", "city_signals", "city_lane_recovery", "city_oncoming",
             "city_static_pass", "city_full_block")
ROVER_SCENARIOS = ("city_rover", "city_recovery")
BLUE = (174, 65, 11, 255)
RED = (20, 22, 207, 255)
WHITE = (245, 245, 245, 255)
TURNAROUND_PLATES = (
    (41.4,-49.0,0.), (41.4,-54.8,0.),
    (39.6,-55.5,-math.pi/2), (34.0,-55.5,-math.pi/2),
    (28.6,-55.5,-math.pi/2), (23.2,-55.5,-math.pi/2),
    (19.0,-55.5,-math.pi/2), (11.6,-54.0,math.pi), (11.6,-49.3,math.pi),
)


def regulatory_face(kind):
    standard=Path(__file__).parent/"sign_faces"/f"{kind}.png"
    if standard.is_file():
        return cv2.imread(str(standard),cv2.IMREAD_UNCHANGED)
    if kind in ("12", "14"):
        return sign_image(kind)
    image = np.zeros((256,256,4), np.uint8)
    if kind == "13" or kind == "25":
        tri = np.array([[128,14],[249,229],[7,229]])
        if kind == "13":
            tri[:,1]=256-tri[:,1]
        cv2.fillConvexPoly(image, tri, RED, cv2.LINE_AA)
        inner=(tri.mean(axis=0)+(tri-tri.mean(axis=0))*.74).astype(np.int32)
        cv2.fillConvexPoly(image, inner, WHITE, cv2.LINE_AA)
        if kind=="25":
            cv2.line(image,(94,174),(167,152),(20,20,20,255),10,cv2.LINE_AA)
            cv2.line(image,(147,166),(162,199),(20,20,20,255),6,cv2.LINE_AA)
            cv2.circle(image,(115,102),11,(20,20,20,255),-1,cv2.LINE_AA)
            cv2.line(image,(114,120),(132,149),(20,20,20,255),12,cv2.LINE_AA)
            cv2.line(image,(132,149),(108,194),(20,20,20,255),10,cv2.LINE_AA)
        return image
    cv2.circle(image,(128,128),123,WHITE,-1,cv2.LINE_AA)
    if kind in ("33","34","35","36","37","38","39"):
        cv2.circle(image,(128,128),114,BLUE,-1,cv2.LINE_AA)
        if kind in ("33","34"):
            points=np.array([[50,111],[146,111],[146,81],[207,128],
                             [146,175],[146,145],[50,145]])
            if kind=="34":
                points[:,0]=256-points[:,0]
            cv2.fillConvexPoly(image,points,WHITE,cv2.LINE_AA)
        elif kind in ("38","39"):
            finish=(187,187) if kind=="38" else (69,187)
            cv2.arrowedLine(image,(127,78),finish,WHITE,24,cv2.LINE_AA,tipLength=.39)
        else:
            cv2.arrowedLine(image,(128,203),(128,51),WHITE,25,cv2.LINE_AA,tipLength=.34)
            if kind!="35":
                cv2.arrowedLine(image,(128,133),(203 if kind=="36" else 53,133),
                                WHITE,19,cv2.LINE_AA,tipLength=.44)
        return image
    cv2.circle(image,(128,128),118,RED,-1,cv2.LINE_AA)
    if kind=="17":
        cv2.rectangle(image,(41,110),(215,146),WHITE,-1)
        return image
    cv2.circle(image,(128,128),94,WHITE,-1,cv2.LINE_AA)
    speeds={"0":20,"1":30,"2":50,"3":60,"4":70,"5":80,"7":100,"8":120}
    if kind in speeds:
        content=str(speeds[kind])
        scale=2.6 if len(content)==2 else 1.9
        (wide,tall),_=cv2.getTextSize(content,cv2.FONT_HERSHEY_DUPLEX,scale,7)
        cv2.putText(image,content,((256-wide)//2,(256+tall)//2),cv2.FONT_HERSHEY_DUPLEX,
                    scale,(16,16,16,255),7,cv2.LINE_AA)
    return image


def street_line(link, name, a, b, width, color, collision=False):
    d=b-a
    box(link,name,(*(a+b)/2,PAINT), (float(np.linalg.norm(d)),width,.014),color,
        math.atan2(d[1],d[0]),collision=collision)


def lane_art(world, network, textures, materials):
    road=static_link(world,"city_lane_paint")
    for a,b in network.edges:
        d=network.direction(a,b)
        length=network.length(a,b)
        edge=3.38*left(d)
        street_line(road,f"edge_{a}_{b}",network.xy[a]+4.4*d+edge,
                    network.xy[b]-4.4*d+edge,.10,"0.94 0.92 0.83 1")
        if a<b:
            for i,at in enumerate(np.arange(5.3,length-5.,5.)):
                street_line(road,f"centre_{a}_{b}_{i}",network.xy[a]+at*d,
                            network.xy[a]+min(at+2.30,length-4.9)*d,
                            .10,"0.94 0.92 0.83 1")
    xs={p[0] for p in network.xy.values()}
    ys={p[1] for p in network.xy.values()}
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    for serial,point in network.markers.items():
        name=f"city_marker_{serial}"
        code=cv2.aruco.generateImageMarker(dictionary,int(serial),90)
        code=cv2.copyMakeBorder(code,15,15,15,15,cv2.BORDER_CONSTANT,value=255)
        cv2.imwrite(str(textures/f"{name}.png"),code)
        materials.append(material_text(name))
        if int(serial)>=900:
            _,_,direction=TURNAROUND_PLATES[int(serial)-900]
            panel(road,name,(*point,GROUND+UPRIGHT_HEIGHT),"0 0 1","1.10 1.10",
                  name,direction-math.pi/2,math.pi/2)
        elif int(serial)>=UPRIGHT_START:
            a,b=network.edges[(int(serial)-UPRIGHT_START)//2]
            direction=network.direction(a,b)
            yaw=math.atan2(direction[1],direction[0])-math.pi/2
            panel(road,name,(*point,GROUND+UPRIGHT_HEIGHT),"0 0 1","1.03 1.03",name,yaw,math.pi/2)
        elif int(serial)>=700:
            panel(road,name,(*point,PAINT+.026),"0 0 1","1.22 1.22",name)
        else:
            horizontal=min(abs(point[1]-y) for y in ys)<min(abs(point[0]-x) for x in xs)
            size="1.90 1.10" if horizontal else "1.10 1.10"
            panel(road,name,(*point,PAINT+.018),"0 0 1",size,name)

    return road


def add_turnaround(world, network):
    network.turnarounds["B1-C1"]=48.
    for i,(x,y) in enumerate(product((17.,21.,25.,29.,33.,37.,40.),(-50.5,-53.))):
        network.markers[str(700+i)]=[x,y]
    for i,(x,y,_) in enumerate(TURNAROUND_PLATES):
        network.markers[str(900+i)]=[x,y]
    for prop in world.findall("include"):
        x,y,*_=map(float,prop.findtext("pose","0 0 0").split())
        if 11.<x<42. and -55.5<y<-48.3:
            world.remove(prop)
    for name,axis,bound in (("sidewalk_20",0,11.9),("sidewalk_23",1,-55.6)):
        sidewalk=world.find(f"model[@name='{name}']")
        if sidewalk is None:
            continue
        for polygon in sidewalk.findall(".//geometry/polyline"):
            vertices=[np.array([float(x) for x in p.text.split()]) for p in polygon.findall("point")]
            clip=[]
            for a,b in zip(vertices[-1:]+vertices[:-1],vertices):
                inside_a,inside_b=a[axis]<=bound,b[axis]<=bound
                if inside_a!=inside_b:
                    clip.append(a+(b-a)*((bound-a[axis])/(b[axis]-a[axis])))
                if inside_b:
                    clip.append(b)
            for p in polygon.findall("point"):
                polygon.remove(p)
            for x,y in clip:
                put(polygon,"point",f"{x:.5f} {y:.5f}")
    road=static_link(world,"turnaround_apron")
    box(road,"paved_apron",(26.6,-51.27,PAINT-.018),(29.4,7.95,.030),"0.31 0.32 0.33 1")
    for i,(a,b) in enumerate(zip([(12,-48.3),(12,-55.20),(41.2,-55.20)],
                                 [(12,-55.20),(41.2,-55.20),(41.2,-48.3)])):
        street_line(road,f"turn_bay_edge_{i}",np.array(a),np.array(b),.115,"0.92 0.88 0.63 1")


def place_signs(world, road, network, textures, materials, scenario):
    placements=[
        ("0","A0","A1",31.),      # Lower the approach speed for the first signal.
        ("1","A1","A2",12.),      # Restore the limit on the two forward exits.
        ("1","A1","B1",12.),
        ("0","A3","B3",14.),      # Residential streets and northeast local access.
        ("0","B3","A3",18.),
        ("0","D3","D4",15.),
        ("0","D4","D3",14.),
        ("1","B2","C2",12.),      # Entries to the east-west through corridor.
        ("1","C2","D2",13.),
        ("1","D2","C2",12.),
        ("14","A2","A3",36.8),    # Stop before entering the unsignalized junction.
        ("14","B2","B3",36.8),
        ("14","D4","C4",56.8),
        ("14","B0","A0",21.8),
        ("14","A3","A4",46.8),
        ("13","B1","C1",51.8),    # Yield on entry to the work-zone junction.
        ("13","D2","D3",36.8),    # Yield at the busy unsignalized east junction.
        ("13","D3","C3",56.8),
        ("13","C4","B4",51.8),
        ("25","B1","C1",24.),     # Advance warning before the C1 closure.
        ("25","B3","C3",24.),     # Advance warning before the C3 closure.
        ("17","C1","D1",7.),      # Both ends of the barricaded street.
        ("17","D1","C1",7.),
    ] if scenario=="city_rover" else [
        ("0","A0","A1",31.),
        ("14","A0","A1",46.8),
        ("1","A1","B1",12.),
        ("12","B1","C1",14.),
        ("13","B1","C1",51.8),
        ("2","C1","D1",27.),
        ("14","C1","D1",56.8),
        ("34","A1","A0",48.),
        ("35","C2","C3",17.),
        ("17","B2","A2",10.),
        ("36","D2","D3",37.),
        ("38","C3","D3",20.),
        ("25","B3","C3",24.),
        ("39","C0","B0",19.),
        ("14","A2","A3",36.8),
        ("13","D2","D3",36.8),
        ("0","D3","D4",15.),
        ("1","A1","A2",12.),
        ("35","A1","A2",35.),
        ("2","A3","B3",12.),
        ("12","C3","D3",12.),
    ]
    if scenario=="city_recovery":
        limits={"0","1","2","3","4","5"}
        for i,(a,b) in enumerate(network.edges):
            if not any((source,target)==(a,b) and kind in limits for kind,source,target,_ in placements):
                # Put a limit close to the junction so routes ending mid-block have one too.
                at=10.5 if (a,b)!=("B1","C1") else 35.
                placements.append((("0","1","2")[i%3],a,b,at))
        placements += [
            ("14","B2","B3",36.8), ("14","D4","C4",56.8), ("14","B0","A0",21.8),
            ("14","A3","A4",46.8), ("13","C0","B0",51.8), ("13","D3","C3",56.8),
            ("13","C4","B4",51.8), ("13","B3","B2",36.8), ("13","D2","C2",56.8),
            ("25","C1","B1",23.), ("25","D3","D2",23.), ("25","B2","C2",23.),
            ("39","D4","D3",22.), ("38","C4","D4",23.), ("39","B3","A3",18.5),
        ]
    placements=[item for item in placements
                if item[0] not in ("13","14") or "-".join(item[1:3]) not in network.signals]
    for kind,a,b,_ in placements:
        if kind not in TURN_ALLOWED:
            continue
        inbound=network.direction(a,b)
        actual=set()
        for c in network.neighbours[b]:
            if c!=a:
                outbound=network.direction(b,c)
                cross=inbound[0]*outbound[1]-inbound[1]*outbound[0]
                actual.add("left" if cross>.5 else "right" if cross<-.5 else "straight")
        if not actual & TURN_ALLOWED[kind]:
            raise ValueError(f"Sign {kind} on {a} to {b} permits no built exit.")
    for kind in sorted({p[0] for p in placements}):
        name=f"city_sign_{kind}"
        cv2.imwrite(str(textures/f"{name}.png"),regulatory_face(kind))
        materials.append(material_text(name))
    truth=[]
    for i,(kind,a,b,at) in enumerate(placements):
        forward=network.direction(a,b)
        lateral=left(forward)
        location=network.lane_point(a,b,at)+1.88*lateral
        yaw=math.atan2(forward[1],forward[0])-math.pi/2
        name=f"roadside_{i}"
        sign=static_link(world,name)
        box(sign,"post",(*location,GROUND+.87),(.075,.075,1.74),"0.41 0.43 0.44 1")
        face=location-.058*forward
        panel(sign,"face",(*face,GROUND+1.80),"0 0 1","1.14 1.14",
              f"city_sign_{kind}",yaw,math.pi/2)
        if kind in ("13","14"):
            line=network.lane_point(a,b,at+2.85)
            street_line(road,f"stop_line_{i}",line-lateral*1.38,line+lateral*1.38,.20,
                        "0.99 0.98 0.92 1")
        truth.append({"class":kind,"edge":[a,b],"location":location.tolist(),"along":at})
    return truth


def place_barriers(world, network, scenario):
    blocked = [("C1","D1",16.),("D1","C1",48.)] if scenario in ROVER_SCENARIOS else []
    if scenario=="city_rover":
        blocked += [("C3","D3",17.)]
    if scenario=="city_recovery":
        blocked += [("C1","C2",12.),("C1","C0",12.)]
    if scenario=="city_static_pass":
        blocked=[("B1","C1",38.)]
    if scenario=="city_full_block":
        blocked=[("B1","C1",56.),("C1","B1",network.length("B1","C1")-56.)]
    for i,(a,b,at) in enumerate(blocked):
        x,y=network.lane_point(a,b,at)
        forward=network.direction(a,b)
        angle=math.atan2(forward[1],forward[0])
        model=put(world,"model",name=f"barrier_{i}")
        pose(model,x,y,GROUND,0.,0.,angle)
        put(model,"static","true")
        link=put(model,"link",name="body")
        box(link,"orange_panel",(0.,0.,.44),(.46,2.92,.60),"1 .24 .025 1")
        box(link,"panel_collision",(0.,0.,.44),(.46,2.92,.60),collision=True)
        for end in (-1,1):
            for j,offset in enumerate((-.92,0.,.92)):
                box(link,f"reflector_{end}_{j}",(end*.235,offset,.44),(.016,.28,.24),"1 .94 .83 1")
        for offset in (-.91,.91):
            box(link,f"foot_{offset}",(0.,offset,.08),(.44,.25,.16),".11 .12 .13 1")
    return blocked


def place_signals(world, road, network, scenario):
    if scenario not in ("city_rover","city_signals"):
        return {}
    junctions={"A1":15.,"B2":6.,"D2":11.} if scenario=="city_rover" else {"A1":6.}
    heads={}
    colors={"red":"1 .016 .022 1","amber":"1 .62 .012 1","green":".013 1 .083 1"}
    for a,b in network.edges:
        if b not in junctions:
            continue
        key=f"{a}-{b}"
        d=network.direction(a,b)
        lateral=left(d)
        length=network.length(a,b)
        stop=network.lane_point(a,b,length-STOP_SETBACK)
        street_line(road,f"signal_stop_{key}",stop-lateral*1.48,stop+lateral*1.48,
                    .23,".98 .97 .90 1")
        anchor=network.lane_point(a,b,length-.83)+2.07*lateral
        yaw=math.atan2(d[1],d[0])
        post=static_link(world,f"signal_housing_{key}")
        box(post,"post",(*anchor,GROUND+1.05),(.11,.11,2.10),".18 .20 .22 1")
        box(post,"housing",(*anchor,GROUND+2.79),(.23,.64,1.32),".009 .013 .020 1",yaw)
        head=anchor-.15*d
        lamps={}
        for phase,height in LAMP_HEIGHTS.items():
            name=f"signal_{phase}_{key}"
            lamp=put(world,"model",name=name)
            put(lamp,"static","true")
            pose(lamp,*head,GROUND+height-12.,0.,0.,0.)
            visual=put(put(lamp,"link",name="lamp"),"visual",name="lens")
            put(visual,"cast_shadows","false")
            put(put(put(visual,"geometry"),"sphere"),"radius",.178)
            material=put(visual,"material")
            for tag in ("ambient","diffuse","emissive"):
                put(material,tag,colors[phase])
            lamps[phase]=name,GROUND+height
        network.signals[key]={"head":head.tolist(),"stop_setback":STOP_SETBACK}
        heads[key]={"stop":stop.tolist(),"head":head.tolist(),"offset":junctions[b],
                    "east_west":bool(abs(d[0])>.5),"lamps":lamps}
    return heads


def place_traffic(world, network, scenario, heads):
    specs=[]
    traffic=[
        ("moving_lead","A0 A1 B1 C1 C0 B0 A0".split(),23.,3.1),
        ("cross_town",["D1","C1","B1","B2","C2","D2","D1"],15.,3.4),
        ("north_service",["B4","B3","C3","D3","D2","C2","B2","A2","A3","A4","B4"],14.,3.2),
    ]
    if scenario in ROVER_SCENARIOS:
        cross_town_route=("D0 C0 B0 B1 C1 C2 D2 D1 D0" if scenario=="city_rover" else
                          "D0 C0 B0 B1 B2 C2 D2 D1 D0")
        traffic=[
            ("moving_lead","A0 A1 A2 A3 B3 B2 B1 B0 A0".split(),23.,3.1),
            ("cross_town",cross_town_route.split(),15.,3.4),
            ("north_service",["B4","B3","C3","C4","D4","D3","D2","C2","B2","A2","A3","A4","B4"],14.,3.2),
        ]
        if scenario=="city_recovery":
            traffic=traffic[1:]
        else:
            traffic += [
                ("west_perimeter","A4 A3 A2 A1 A0 B0 C0 D0 D1 D2 D3 D4 C4 B4 A4".split(),20.,3.6),
                ("east_local","C2 D2 D3 D4 C4 C3 C2".split(),27.,4.2),
                ("market_local","B2 B1 B0 C0 C1 C2 B2".split(),16.,3.55),
                ("northwest","B3 A3 A4 B4 C4 C3 B3".split(),22.,3.75),
                ("south_loop","C0 D0 D1 D2 C2 C1 C0".split(),26.,4.05),
            ]
    elif scenario != "city_open":
        traffic=traffic[1:]
    if scenario in ("city_bypass","city_signals","city_lane_recovery","city_static_pass","city_full_block"):
        traffic=[]
    if scenario=="city_oncoming":
        traffic=[("oncoming","C1 B1 A1 A0 B0 C0 D0 D1 C1".split(),9.,4.6)]
    parked=[]
    if scenario in ("city_closure","city_blocked","city_right"):
        parked=[("C1","D1",16.), ("D1","C1",network.length("C1","D1")-17.)]
    if scenario in ("city_blocked","city_right"):
        parked.append(("C1","C2",12.))
    if scenario=="city_blocked":
        parked.append(("C1","C0",12.))
    if scenario in ("city_bypass","city_oncoming"):
        parked=[("B1","C1",39.)]
    if scenario=="city_lane_recovery":
        parked=[("B1","C1",56.)]
    if scenario=="city_rover":
        parked=[("B2","C2",31.)]
    for i,(a,b,at) in enumerate(parked):
        point=network.lane_point(a,b,at)
        direction=network.direction(a,b)
        add_car(world,f"traffic_parked_{i}",*point,math.atan2(direction[1],direction[0]))
    for name,route,offset,speed in traffic:
        if any(a==c for a,_,c in zip([route[-2],*route[:-1]],route,[*route[1:],route[1]])):
            raise ValueError(f"Traffic loop {name} contains a U-turn.")
        path,offset=network.loop_path(route,offset)
        point=point_at(path,offset)
        ahead=point_at(path,offset+1.)-point
        key=f"traffic_{name}"
        add_car(world,key,*point,math.atan2(ahead[1],ahead[0]))
        gates=[]
        # The cyclic lists repeat their first junction once, at the end.
        for a,b,c in zip(route,route[1:],[*route[2:],route[1]]):
            head=heads.get(f"{a}-{b}")
            entry=network.lane_point(a,b,network.length(a,b)-STOP_SETBACK)
            exit=network.lane_point(b,c,7.6)
            miss,distance,_=nearest(path,entry)
            exit_miss,release,_=nearest(path,exit)
            if miss>.6 or exit_miss>.8:
                raise ValueError(f"Traffic path {name} misses the junction boundaries at {b}.")
            gates.append(dict(junction=b,distance=distance,release=release,signalized=head is not None,
                              offset=head["offset"] if head else 0.,
                              east_west=head["east_west"] if head else False))
        specs.append(dict(name=key,path=path.tolist(),offset=offset,speed=speed,gates=gates))
    if specs or heads:
        plugin=put(world,"plugin",name="city_traffic",filename="libleftdrive_city_traffic.so")
        put(plugin,"start_delay",4.)
        for head in heads.values():
            entry=put(plugin,"signal")
            put(entry,"offset",head["offset"])
            put(entry,"east_west",str(head["east_west"]).lower())
            for phase,(model,height) in head["lamps"].items():
                bulb=put(entry,phase)
                put(bulb,"model",model)
                put(bulb,"height",height)
        for car in specs:
            entry=put(plugin,"actor")
            put(entry,"model",car["name"])
            put(entry,"offset",car["offset"])
            put(entry,"speed",car["speed"])
            for gate in car["gates"]:
                element=put(entry,"signal_gate")
                put(element,"junction",gate["junction"])
                put(element,"distance",gate["distance"])
                put(element,"release",gate["release"])
                put(element,"signalized",str(gate["signalized"]).lower())
                put(element,"offset",gate["offset"])
                put(element,"east_west",str(gate["east_west"]).lower())
            for x,y in car["path"]:
                put(entry,"waypoint",f"{x:.4f} {y:.4f}")
    return specs


def build_city(root, output, scenario, seed, ros_prefix, start_name, destination):
    world_xml, world, models, city_models=base_world(root,seed,(-67,124,-110,105))
    network=RoadMap.from_world(world)
    edge,start,direction=network.address(start_name)
    end_edge,end=None,None
    if destination!="manual":
        end_edge,end,_=network.address(destination)
        if not network.search(edge,destination,here=start):
            raise ValueError(f"No legal route from {start_name} to {destination}")
    yaw=math.atan2(direction[1],direction[0])
    world.find("gui/camera/pose").text=f"{start[0]-10} {start[1]-11} 17 0 .40 {yaw}"
    map_file=output/"city_map.json"
    art=output/"models/scenario_art"
    textures=art/"materials/textures"
    scripts=art/"materials/scripts"
    textures.mkdir(parents=True,exist_ok=True)
    scripts.mkdir(parents=True,exist_ok=True)
    materials=[]
    if scenario in ROVER_SCENARIOS or scenario in ("city_lane_recovery","city_full_block"):
        add_turnaround(world,network)
    road=lane_art(world,network,textures,materials)
    heads=place_signals(world,road,network,scenario)
    signs=place_signs(world,road,network,textures,materials,scenario)
    specs=place_traffic(world,network,scenario,heads)
    barriers=place_barriers(world,network,scenario)
    vehicle(world,(*start,GROUND+.015,0.,0.,yaw),ros_prefix,max_speed=6.6,command_timeout_ms=850)
    for name,item in network.addresses.items():
        _,point,d=network.address(name)
        shoulder=point+left(d)*2.6
        plaque=np.full((88,384,4),(80,65,27,255),dtype=np.uint8)
        cv2.putText(plaque,item["name"],(13,55),cv2.FONT_HERSHEY_DUPLEX,.84,WHITE,2,cv2.LINE_AA)
        texture=f"address_{name}"
        cv2.imwrite(str(textures/f"{texture}.png"),plaque)
        materials.append(material_text(texture))
        part=static_link(world,f"address_board_{name}")
        panel(part,"face",(*shoulder,GROUND+1.7),"0 0 1","2.45 .57",
              texture,math.atan2(d[1],d[0])-math.pi/2,math.pi/2)
    (scripts/"city.material").write_text("".join(materials))
    world_xml.write(output/"mission.world",encoding="utf-8",xml_declaration=True)
    map_file.write_text(json.dumps(dict(nodes=network.nodes,markers=network.markers,
                                        addresses=network.addresses,turnarounds=network.turnarounds,
                                        signals=network.signals)))
    manifest=dict(scenario=scenario,seed=seed,start=start_name,destination=destination,
                  start_xy=start.tolist(),goal_xy=None if end is None else end.tolist(),
                  goal_edge=end_edge,signs=signs,barriers=barriers,signals=heads,
                  traffic=specs,models=[str(art.parent),str(city_models),str(models)])
    (output/"truth.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest
