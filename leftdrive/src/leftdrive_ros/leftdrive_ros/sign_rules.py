"""GTSRB class-to-behavior policy. Class IDs are independent of checkpoint indices."""

SPEED_LIMITS = dict(zip(map(str, range(9)),(20,30,50,60,70,80,80,100,120)))
END_SPEED = {"6","32"}
TURN_ALLOWED = {"33":{"right"}, "34":{"left"}, "35":{"straight"},
                "36":{"straight","right"}, "37":{"straight","left"}}
HAZARDS = {
    "18":"general danger", "19":"left curve", "20":"right curve", "21":"double curve",
    "22":"bumpy road", "23":"slippery road", "24":"road narrows", "25":"road works",
    "26":"traffic signals ahead", "27":"pedestrians", "28":"children",
    "29":"bicycles", "30":"ice or snow", "31":"wild animals",
}


def rule(class_id):
    if class_id in END_SPEED:
        return "end speed restriction"
    if class_id in SPEED_LIMITS:
        return f"speed limit {SPEED_LIMITS[class_id]} km/h"
    if class_id in TURN_ALLOWED:
        return "only " + " or ".join(sorted(TURN_ALLOWED[class_id]))
    if class_id in HAZARDS:
        return HAZARDS[class_id]
    return {
        "9":"no passing", "10":"trucks may not pass", "11":"priority at next junction",
        "12":"priority road", "13":"yield", "14":"stop", "15":"closed to vehicles",
        "16":"closed to trucks", "17":"no entry", "38":"keep right", "39":"keep left",
        "40":"roundabout", "41":"end no passing", "42":"end truck no passing",
    }[class_id]


def permitted_turns(classes, probabilities, mode):
    """Return maneuver agreement across plausible mandatory-direction signs."""
    scores=sorted(zip(probabilities,classes),reverse=True)
    primary,label=scores[0]
    if label not in TURN_ALLOWED or primary<.44 or (mode=="abstain" and primary<.76):
        return set()
    supported=set(TURN_ALLOWED[label])
    if mode=="consensus":
        for score,other in scores[1:5]:
            if other in TURN_ALLOWED and score>=max(.09,.28*primary):
                supported.intersection_update(TURN_ALLOWED[other])
    return supported
