"""Lane graph derived from CitySim road geometry. No mission route or rules are stored here."""
from dataclasses import dataclass, field
from functools import cached_property
import heapq
import math

import numpy as np
from .geometry import nearest, point_at

LANE = 1.85
TURN_RADIUS = 5.2
UPRIGHT_START = 750
UPRIGHT_HEIGHT = 1.20


def left(direction):
    return np.array([-direction[1], direction[0]])


def unit(value):
    return value / np.linalg.norm(value)


def along_polyline(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def densify(points, step=.45):
    points = np.asarray(points)
    arc = along_polyline(points)
    samples = np.linspace(0., arc[-1], max(2, int(math.ceil(arc[-1] / step)) + 1))
    return np.column_stack([np.interp(samples, arc, values) for values in points.T])


@dataclass
class RoadMap:
    nodes: dict
    addresses: dict
    markers: dict
    turnarounds: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)

    @classmethod
    def from_world(cls, world):
        roads = world.findall("road")
        xs = sorted({float(road.findtext("point").split()[0]) for road in roads
                     if road.get("name") in {f"road_y_{i}" for i in range(1, 5)}})
        ys = sorted({float(road.findtext("point").split()[1]) for road in roads
                     if road.get("name").startswith("road_x_")})
        nodes = {f"{col}{row}": [x, y] for col, x in zip("ABCD", xs)
                 for row, y in enumerate(ys)}
        addresses = {
            "depot": {"edge": ["A0", "A1"], "offset": 12., "name": "Southwest Depot"},
            "northeast": {"edge": ["D3", "D4"], "offset": 39., "name": "Northeast Logistics"},
            "market-entry": {"edge": ["B1", "C1"], "offset": 13., "name": "Market West"},
            "market": {"edge": ["B1", "C1"], "offset": 31., "name": "Market Square"},
            "library": {"edge": ["A3", "A4"], "offset": 26., "name": "West Library"},
            "harbour": {"edge": ["D4", "D3"], "offset": 25., "name": "Harbour Offices"},
            "workshop": {"edge": ["C2", "B2"], "offset": 27., "name": "Central Workshop"},
            "south": {"edge": ["C0", "B0"], "offset": 27., "name": "South Service Yard"},
            "east": {"edge": ["C1", "D1"], "offset": 41., "name": "East Exchange"},
            "west": {"edge": ["B1", "A1"], "offset": 14., "name": "West Exchange"},
        }
        result = cls(nodes, addresses, {})
        serial = 0
        for a, b in result.edges:
            length = result.length(a, b)
            for distance in np.linspace(4.9, length-4.9, int((length-9.8)/4.35)+2):
                result.markers[str(serial)] = result.lane_point(a, b, distance).tolist()
                serial += 1
        if serial>UPRIGHT_START or UPRIGHT_START+2*len(result.edges)>1000:
            raise ValueError("Fiducial dictionary full.")
        for i,(a,b) in enumerate(result.edges):
            direction=result.direction(a,b)
            ahead=result.xy[b]+6.35*direction
            shoulder=4.18*left(direction)
            result.markers[str(UPRIGHT_START+2*i)]=(ahead+shoulder).tolist()
            result.markers[str(UPRIGHT_START+2*i+1)]=(ahead-shoulder).tolist()
        return result

    @cached_property
    def xy(self):
        return {name: np.asarray(point, float) for name, point in self.nodes.items()}

    @cached_property
    def neighbours(self):
        adjacent = {k: [] for k in self.xy}
        for v, a in self.xy.items():
            for direction in (np.array([1,0]), np.array([-1,0]), np.array([0,1]), np.array([0,-1])):
                candidates = [(float((b-a)@direction), w) for w, b in self.xy.items()
                              if (b-a)@direction > 0 and (b-a)@left(direction) == 0]
                if candidates:
                    adjacent[v].append(min(candidates)[1])
        return adjacent

    @cached_property
    def edges(self):
        return [(a,b) for a in sorted(self.xy) for b in sorted(self.neighbours[a])]

    def direction(self, a, b):
        return unit(self.xy[b]-self.xy[a])

    def length(self, a, b):
        return float(np.linalg.norm(self.xy[b]-self.xy[a]))

    def lane_point(self, a, b, distance):
        d = self.direction(a,b)
        return self.xy[a]+distance*d+LANE*left(d)

    def address(self, name):
        if name in self.addresses:
            item=self.addresses[name]
            a,b=item["edge"]
            return (a,b),self.lane_point(a,b,item["offset"]),self.direction(a,b)
        try:
            x,y=map(float,name.split(","))
        except (ValueError, AttributeError):
            raise ValueError(f"Unknown address {name!r}. Select a name or a point x,y.") from None
        query=np.array([x,y])
        if not np.all(np.isfinite(query)):
            raise ValueError("Destination coordinates must be finite.")
        possibilities=[]
        for a,b in self.edges:
            direction=self.direction(a,b)
            origin=self.lane_point(a,b,0.)
            at=float(np.clip((query-origin)@direction,8.,self.length(a,b)-8.))
            point=origin+at*direction
            possibilities.append((float(np.linalg.norm(point-query)),a,b,point,direction))
        distance,a,b,point,direction=min(possibilities,key=lambda entry:entry[:3])
        if distance>6.:
            raise ValueError(f"Point {name} is more than 6 m from a mapped roadside arrival zone.")
        return (a,b),point,direction

    def infer_edge(self, point, direction):
        candidates = []
        for a,b in self.edges:
            heading = self.direction(a,b)
            delta = point-self.lane_point(a,b,0.)
            along = delta@heading
            if -1.5<along<self.length(a,b)+1.5 and direction@heading>.70:
                candidates.append((abs(delta@left(heading)),a,b))
        if not candidates:
            return None
        distance,a,b=min(candidates)
        return (a,b) if distance<2.25 else None

    def search(self, first, destination, excluded=frozenset(), legal=None, here=None):
        target, position, _ = self.address(destination)
        queue = [(0., first, True, [first[0],first[1]])]
        best = {(first,True):0.}
        while queue:
            cost, (a,b), initial, route = heapq.heappop(queue)
            if cost>best[((a,b),initial)]:
                continue
            if (a,b)==target:
                if not initial or here is None or (position-here)@self.direction(a,b)>-.45:
                    return route
            current = self.direction(a,b)
            for c in self.neighbours[b]:
                if c==a or (b,c) in excluded or (initial and legal is not None and c not in legal):
                    continue
                new_cost=cost+self.length(b,c)+(5.0 if abs(current@self.direction(b,c))<.5 else 0.)
                next_edge=(b,c)
                if new_cost<best.get((next_edge,False),math.inf):
                    best[(next_edge,False)]=new_cost
                    heapq.heappush(queue,(new_cost,next_edge,False,[*route,c]))
        return None

    def loop_path(self, nodes, initial_offset):
        a,b=nodes[:2]
        seam=self.lane_point(a,b,8.)
        path=self.route_path([nodes[-2],*nodes,b])
        split=len(path)//2
        start=nearest(path[:split],seam)[1]
        end=along_polyline(path)[split]+nearest(path[split:],seam)[1]
        arc=along_polyline(path)
        loop=np.vstack([seam,path[(arc>start+.1)&(arc<end-.1)],seam])
        return loop, nearest(loop,self.lane_point(a,b,initial_offset))[1]

    def turnaround_path(self, edge):
        key="-".join(edge)
        if key not in self.turnarounds:
            return None
        a,b=edge
        forward=self.direction(*edge)
        lateral=left(forward)
        anchor=self.lane_point(a,b,self.turnarounds[key])
        radius=4.8
        turn=[anchor+radius*(math.sin(theta)*forward-(1-math.cos(theta))*lateral)
              for theta in np.linspace(0.,math.pi,37)]
        shift=2*radius-2*LANE
        merge=[turn[-1]-14*t*forward+shift*(3*t*t-2*t*t*t)*lateral
               for t in np.linspace(0.,1.,35)[1:]]
        return densify([anchor-8*forward,*turn,*merge,merge[-1]-5*forward],step=.22)

    def route_path(self, route, end=None):
        start=self.lane_point(*route[:2],0.)
        path=[start]
        for a,b,c in zip(route,route[1:],route[2:]):
            d,e=self.direction(a,b),self.direction(b,c)
            if d@e>.5:
                path.append(self.lane_point(a,b,self.length(a,b)))
                continue
            vertex=self.xy[b]+LANE*(left(d)+left(e))
            start_turn=vertex-d*TURN_RADIUS
            center=start_turn+e*TURN_RADIUS
            for angle in np.linspace(0.,math.pi/2,24):
                path.append(center + TURN_RADIUS*(-e*math.cos(angle)+d*math.sin(angle)))
        path.append(self.lane_point(*route[-2:],self.length(*route[-2:])) if end is None else end)
        return densify(path)
