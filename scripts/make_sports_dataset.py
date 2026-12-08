#!/usr/bin/env python3
"""Hand-written sports-rules dataset whose answers anyone can check by reading them.

  python3 scripts/make_sports_dataset.py            # writes data/sports/
  python3 -m evals.run_eval --data data/sports --split all --llm offline

dev      football + basketball  (taxonomy: sports_taxonomy.json)
heldout  tennis + cricket       (same taxonomy)
surprise rugby + hockey + volleyball, against the same concepts re-coded as a CSV with different IDs
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# (id, label, definition, synonyms, parent)
TERMS = [
    ("SCO", "Scoring", "How points, goals and results are counted.", [], None),
    ("SCO.GOAL", "Goal or try scored", "When a goal, try, touchdown or basket counts as scored.", ["goal", "try", "touchdown", "basket scored"], "SCO"),
    ("SCO.VAL", "Points value", "How many points or runs a particular score is worth.", ["points", "worth", "runs", "three-pointer"], "SCO"),
    ("SCO.RES", "Winning a game or match", "How a game, set or match is won, including draws.", ["winner", "won", "draw", "result"], "SCO"),
    ("SCO.RES.TIE", "Tie-break", "Method used to separate teams or players who are level.", ["tie-break", "penalty shoot-out", "super over", "decider"], "SCO.RES"),
    ("TIM", "Time and duration", "Rules about how long play lasts and when it pauses.", [], None),
    ("TIM.LEN", "Match length", "How long a match, half, quarter or period lasts.", ["duration", "halves", "quarters", "periods", "minutes"], "TIM"),
    ("TIM.BRK", "Interval", "Scheduled break between halves, quarters, sets or ends.", ["half-time", "interval", "break", "change of ends"], "TIM"),
    ("TIM.OT", "Extra time", "Additional playing time when the score is level.", ["overtime", "extra time", "extra period"], "TIM"),
    ("TIM.OUT", "Timeout", "Pause in play requested by a team or coach.", ["time-out", "timeout", "team timeout"], "TIM"),
    ("TIM.CLK", "Shot or serve clock", "Limit on how long a team or player may take to shoot, serve or bowl.", ["shot clock", "serve clock", "seconds to shoot", "time violation"], "TIM"),
    ("TIM.STP", "Stoppage time", "Time added on for stoppages such as injuries and substitutions.", ["added time", "injury time", "stoppages"], "TIM"),
    ("FOU", "Fouls and misconduct", "Offences committed by players during play.", [], None),
    ("FOU.CON", "Illegal contact", "Physical fouls such as tripping, pushing, holding, charging or dangerous tackles.", ["trip", "push", "hold", "tackle", "charging"], "FOU"),
    ("FOU.HAN", "Handling offence", "Deliberately touching the ball with the hand or arm where that is not allowed.", ["handball", "handles the ball", "hand or arm"], "FOU"),
    ("FOU.UNS", "Unsporting behaviour", "Dissent, abuse, faking a foul, damaging equipment in anger or other unsporting conduct.", ["dissent", "diving", "simulation", "abuse", "unsportsmanlike"], "FOU"),
    ("FOU.POS", "Position offence", "Being in an illegal position, such as offside or staying too long in a restricted area.", ["offside", "out of position", "three seconds"], "FOU"),
    ("SAN", "Sanctions", "Penalties imposed on players, coaches or clubs.", [], None),
    ("SAN.CAU", "Caution", "Formal warning given to a player, such as a yellow card.", ["yellow card", "booking", "warning", "cautioned"], "SAN"),
    ("SAN.SND", "Sending-off", "Player ordered to leave the field for the rest of the match.", ["red card", "sent off", "ejection", "disqualified"], "SAN"),
    ("SAN.TMP", "Temporary suspension", "Player removed from play for a fixed time before returning.", ["sin bin", "temporary suspension", "minutes off"], "SAN"),
    ("SAN.BAN", "Match ban", "Suspension of a player from future matches.", ["suspended", "ban", "banned for"], "SAN"),
    ("SAN.FIN", "Fine", "Money penalty imposed on a player, coach or club.", ["fined", "financial penalty"], "SAN"),
    ("SAN.FOU", "Foul limit", "Number of fouls after which a player must leave or the team is penalised.", ["personal fouls", "fouled out", "team fouls"], "SAN"),
    ("RST", "Restarts and set pieces", "How play starts and restarts.", [], None),
    ("RST.KO", "Start of play", "How the match or a period begins, such as a kick-off or jump ball.", ["kick-off", "tip-off", "jump ball", "start of play"], "RST"),
    ("RST.FK", "Free kick", "Kick awarded to the opposing team after an offence.", ["direct free kick", "indirect free kick"], "RST"),
    ("RST.PEN", "Penalty", "Penalty kick, penalty shot or penalty stroke awarded for a serious offence.", ["penalty kick", "spot kick", "penalty stroke"], "RST"),
    ("RST.FT", "Free throw", "Unopposed shot awarded in basketball after certain fouls.", ["free throws", "foul shot"], "RST"),
    ("RST.TI", "Throw-in and out of play", "How play restarts when the ball leaves the field over a side line.", ["throw-in", "lineout", "out of bounds", "touch line"], "RST"),
    ("RST.CK", "Corner and goal kick", "Restarts when the ball goes out over the goal line.", ["corner kick", "goal kick"], "RST"),
    ("PLY", "Players and teams", "Rules about who plays and how teams are made up.", [], None),
    ("PLY.NUM", "Team size", "Number of players allowed on the field or in a squad.", ["number of players", "eleven players", "minimum players", "squad size"], "PLY"),
    ("PLY.SUB", "Substitutions", "Replacing players during a match.", ["substitute", "replacement", "change of player"], "PLY"),
    ("PLY.SUB.LIM", "Substitution limit", "Maximum number of substitutions a team may make.", ["maximum substitutes", "number of substitutions"], "PLY.SUB"),
    ("PLY.SUB.CON", "Concussion substitute", "Extra or like-for-like replacement for a player with a head injury.", ["concussion replacement", "concussion substitute"], "PLY.SUB"),
    ("PLY.CAP", "Captain", "Role and duties of the team captain.", ["captain", "skipper"], "PLY"),
    ("PLY.ELI", "Eligibility", "Who may play, such as age, registration or nationality rules.", ["eligible", "registered", "age limit", "nationality"], "PLY"),
    ("EQP", "Equipment", "Rules about the ball, clothing and gear.", [], None),
    ("EQP.BAL", "Ball specification", "Size, weight, shape and pressure of the ball.", ["ball size", "circumference", "weight of the ball", "inflation"], "EQP"),
    ("EQP.KIT", "Kit and uniform", "Shirts, numbers and colours players must wear.", ["jersey", "shirt", "numbers", "colours", "uniform"], "EQP"),
    ("EQP.PRO", "Protective equipment", "Mandatory safety gear such as shin guards, helmets or mouthguards.", ["shin guards", "helmet", "mouthguard", "pads"], "EQP"),
    ("EQP.RAC", "Racket, bat and stick", "Rules for the size and shape of rackets, bats and sticks.", ["racket", "bat", "stick"], "EQP"),
    ("FLD", "Field of play", "The playing area and its fixtures.", [], None),
    ("FLD.DIM", "Field dimensions", "Length, width and size of the pitch or court.", ["length", "width", "metres", "size of the court"], "FLD"),
    ("FLD.MRK", "Markings", "Lines, areas and circles marked on the playing surface.", ["lines", "penalty area", "three-point line", "crease"], "FLD"),
    ("FLD.GOA", "Goals, baskets and nets", "Goalposts, crossbar, basket ring and net, and their height.", ["goalposts", "crossbar", "basket", "ring", "net height"], "FLD"),
    ("OFF", "Officials", "Referees, umpires and how decisions are made.", [], None),
    ("OFF.AUT", "Referee authority", "Powers of the referee or umpire, whose decisions are final.", ["referee", "umpire", "decision is final"], "OFF"),
    ("OFF.VID", "Video review", "Use of video or electronic replays to check or overturn decisions.", ["VAR", "video assistant referee", "television match official", "replay", "third umpire"], "OFF"),
    ("OFF.CHL", "Player challenge", "Request by a player, captain or team for a decision to be reviewed.", ["challenge", "appeal", "review request", "DRS"], "OFF"),
    ("SAF", "Safety and welfare", "Protecting players and stopping play when unsafe.", [], None),
    ("SAF.INJ", "Injury and concussion", "Handling injured players, including head injuries and concussion checks.", ["injury", "concussion", "head injury", "medical"], "SAF"),
    ("SAF.WEA", "Weather and conditions", "Suspending or abandoning play because of rain, lightning, heat or bad light.", ["rain", "lightning", "bad light", "heat"], "SAF"),
    ("SAF.DOP", "Anti-doping", "Prohibited substances and drug testing.", ["doping", "prohibited substance", "drug test"], "SAF"),
]

# Each provision: (section heading, text, [(term_id, evidence)], [(parent_id, label, evidence)], abstain)
DOCS = {
    "dev": [
        ("football-laws", "Football Rules", [
            ("Law 7 - Duration of the match", "A match lasts two equal halves of 45 minutes.", [("TIM.LEN", "two equal halves of 45 minutes")], [], False),
            ("Law 7 - Duration of the match", "Players are entitled to an interval at half-time, not exceeding 15 minutes.", [("TIM.BRK", "an interval at half-time, not exceeding 15 minutes")], [], False),
            ("Law 7 - Duration of the match", "The referee adds on time lost through substitutions, injuries and other stoppages at the end of each half.", [("TIM.STP", "adds on time lost through substitutions, injuries and other stoppages")], [], False),
            ("Law 10 - Determining the outcome", "A goal is scored when the whole of the ball passes over the goal line, between the goalposts and under the crossbar.", [("SCO.GOAL", "A goal is scored when the whole of the ball passes over the goal line")], [], False),
            ("Law 10 - Determining the outcome", "If the score is level at the end of extra time, the winner is decided by a penalty shoot-out.", [("SCO.RES.TIE", "the winner is decided by a penalty shoot-out")], [], False),
            ("Law 3 - The players", "A match may not start if either team has fewer than seven players.", [("PLY.NUM", "fewer than seven players")], [], False),
            ("Law 3 - The players", "Each team may use a maximum of five substitutes during the match.", [("PLY.SUB.LIM", "a maximum of five substitutes")], [], False),
            ("Law 12 - Fouls and misconduct", "A direct free kick is awarded if a player trips or pushes an opponent.", [("RST.FK", "A direct free kick is awarded"), ("FOU.CON", "trips or pushes an opponent")], [], False),
            ("Law 12 - Fouls and misconduct", "A player who deliberately handles the ball to deny an obvious goal is sent off.", [("FOU.HAN", "deliberately handles the ball"), ("SAN.SND", "is sent off")], [], False),
            ("Law 12 - Fouls and misconduct", "A player is shown a yellow card for persistent dissent towards the referee.", [("SAN.CAU", "shown a yellow card"), ("FOU.UNS", "persistent dissent towards the referee")], [], False),
            ("Law 12 - Fouls and misconduct", "A player who is sent off may not take further part in the match and receives an automatic one-match ban.", [("SAN.SND", "A player who is sent off may not take further part in the match"), ("SAN.BAN", "an automatic one-match ban")], [], False),
            ("Law 14 - The penalty kick", "A penalty kick is awarded if a defender commits a direct free kick offence inside their own penalty area.", [("RST.PEN", "A penalty kick is awarded")], [], False),
            ("Law 11 - Offside", "A player is in an offside position if any part of the body is nearer to the opponents' goal line than both the ball and the second-last opponent.", [("FOU.POS", "is in an offside position")], [], False),
            ("Law 15 - The throw-in", "When the whole of the ball passes over the touch line, play restarts with a throw-in.", [("RST.TI", "play restarts with a throw-in")], [], False),
            ("Law 4 - The players' equipment", "All players must wear shin guards covered entirely by their socks.", [("EQP.PRO", "must wear shin guards")], [], False),
            ("Law 4 - The players' equipment", "Players must not wear any kind of jewellery, including rings and earrings.", [], [("EQP", "Jewellery ban", "must not wear any kind of jewellery")], False),
            ("Law 2 - The ball", "The ball must be spherical, with a circumference of between 68 cm and 70 cm.", [("EQP.BAL", "a circumference of between 68 cm and 70 cm")], [], False),
            ("Law 5 - The referee", "The decisions of the referee on facts connected with play are final.", [("OFF.AUT", "decisions of the referee on facts connected with play are final")], [], False),
            ("Law 5 - The referee", "The video assistant referee may assist the referee only in the case of a clear and obvious error.", [("OFF.VID", "The video assistant referee may assist the referee")], [], False),
            ("Law 8 - The start of play", "The referee tosses a coin, and the team that wins the toss decides which goal to attack in the first half.", [], [("RST", "Coin toss", "the team that wins the toss decides which goal to attack")], False),
            ("Law 5 - The referee", "If a player suffers a suspected concussion, they must be removed from the field and may not return.", [("SAF.INJ", "suffers a suspected concussion")], [], False),
            ("Introduction", "These Laws are published in English, French, German and Spanish.", [], [], True),
        ]),
        ("basketball-rules", "Basketball Rules", [
            ("Rule 8 - Playing time", "A game consists of four quarters of 10 minutes each.", [("TIM.LEN", "four quarters of 10 minutes each")], [], False),
            ("Rule 8 - Playing time", "If the score is tied at the end of the fourth quarter, the game continues with an overtime period of five minutes.", [("TIM.OT", "an overtime period of five minutes")], [], False),
            ("Rule 8 - Playing time", "Each team is entitled to two timeouts in the first half and three in the second half.", [("TIM.OUT", "entitled to two timeouts in the first half")], [], False),
            ("Rule 9 - Beginning of the game", "The game begins with a jump ball in the centre circle.", [("RST.KO", "begins with a jump ball")], [], False),
            ("Rule 16 - Scoring", "A field goal from beyond the three-point line counts three points.", [("SCO.VAL", "counts three points")], [], False),
            ("Rule 29 - Shot clock", "A team must attempt a shot within 24 seconds of gaining possession of the ball.", [("TIM.CLK", "attempt a shot within 24 seconds")], [], False),
            ("Rule 26 - Three seconds", "An offensive player must not remain in the opponents' restricted area for more than three consecutive seconds.", [("FOU.POS", "must not remain in the opponents' restricted area for more than three consecutive seconds")], [], False),
            ("Rule 40 - Five fouls", "A player who commits five fouls must leave the game immediately.", [("SAN.FOU", "A player who commits five fouls must leave the game")], [], False),
            ("Rule 43 - Free throws", "A player who is fouled in the act of shooting is awarded two free throws.", [("RST.FT", "is awarded two free throws")], [], False),
            ("Rule 36 - Unsporting conduct", "A player who fakes being fouled will receive a warning, and a technical foul for any repeat.", [("FOU.UNS", "fakes being fouled"), ("SAN.CAU", "will receive a warning")], [], False),
            ("Rule 4 - Teams", "Each team has no more than 12 players entitled to play, five of whom are on the court at any time.", [("PLY.NUM", "five of whom are on the court at any time")], [], False),
            ("Rule 4 - Teams", "Players must wear shirts with numbers clearly visible on the front and back.", [("EQP.KIT", "wear shirts with numbers clearly visible")], [], False),
            ("Rule 2 - Court", "The playing court measures 28 metres in length and 15 metres in width.", [("FLD.DIM", "28 metres in length and 15 metres in width")], [], False),
            ("Rule 3 - Equipment", "The ring of the basket is placed 3.05 metres above the floor.", [("FLD.GOA", "The ring of the basket is placed 3.05 metres above the floor")], [], False),
            ("Rule 5 - Reserved", "This rule is intentionally left blank.", [], [], True),
        ]),
    ],
    "heldout": [
        ("tennis-rules", "Tennis Rules", [
            ("Rule 5 - Scoring in a game", "A player wins a game by winning four points with a margin of at least two points.", [("SCO.RES", "wins a game by winning four points with a margin of at least two points")], [], False),
            ("Rule 5 - Scoring in a set", "At six games all, a tie-break game is played to decide the set.", [("SCO.RES.TIE", "a tie-break game is played to decide the set")], [], False),
            ("Rule 29 - Continuous play", "The server must serve within 25 seconds of the end of the previous point.", [("TIM.CLK", "must serve within 25 seconds")], [], False),
            ("Rule 29 - Continuous play", "Players are allowed a 90-second break at each change of ends.", [("TIM.BRK", "a 90-second break at each change of ends")], [], False),
            ("Rule 30 - Electronic review", "Each player may make three unsuccessful challenges per set to have a line call reviewed.", [("OFF.CHL", "three unsuccessful challenges per set")], [], False),
            ("Code of conduct", "A player who breaks a racket in anger receives a code violation warning and may be fined.", [("FOU.UNS", "breaks a racket in anger"), ("SAN.CAU", "receives a code violation warning"), ("SAN.FIN", "may be fined")], [], False),
            ("Appendix - The racket", "The racket frame must not exceed 73.7 cm in overall length.", [("EQP.RAC", "The racket frame must not exceed 73.7 cm in overall length")], [], False),
            ("Rule 29 - Continuous play", "Play is suspended when rain makes the court unsafe.", [("SAF.WEA", "Play is suspended when rain makes the court unsafe")], [], False),
            ("Officials", "The chair umpire's decision on a point of law is final.", [("OFF.AUT", "decision on a point of law is final")], [], False),
            ("Officials", "Ball persons must stand still at the back of the court while a point is being played.", [], [("OFF", "Ball persons", "Ball persons must stand still at the back of the court")], False),
        ]),
        ("cricket-laws", "Cricket Laws", [
            ("Law 1 - The players", "Each side consists of eleven players, one of whom shall be captain.", [("PLY.NUM", "Each side consists of eleven players"), ("PLY.CAP", "one of whom shall be captain")], [], False),
            ("Law 19 - Boundaries", "A batter who hits the ball over the boundary without it touching the ground scores six runs.", [("SCO.VAL", "scores six runs")], [], False),
            ("Playing conditions", "If the scores are level at the end of the match, a super over is played to decide the winner.", [("SCO.RES.TIE", "a super over is played to decide the winner")], [], False),
            ("Law 2 - The umpires", "The umpires shall suspend play if the light becomes dangerous for the batters.", [("SAF.WEA", "suspend play if the light becomes dangerous")], [], False),
            ("Playing conditions", "A batter must wear a helmet when facing fast bowling.", [("EQP.PRO", "must wear a helmet")], [], False),
            ("Law 5 - The bat", "The bat shall not be more than 108 mm wide.", [("EQP.RAC", "The bat shall not be more than 108 mm wide")], [], False),
            ("Playing conditions", "A team may replace a player who suffers a concussion with a like-for-like substitute.", [("PLY.SUB.CON", "replace a player who suffers a concussion with a like-for-like substitute")], [], False),
            ("Playing conditions", "A captain may ask for an on-field decision to be reviewed by the third umpire using the Decision Review System.", [("OFF.CHL", "ask for an on-field decision to be reviewed"), ("OFF.VID", "the third umpire using the Decision Review System")], [], False),
            ("Anti-doping", "Any player found to have used a prohibited substance will be banned for up to four years.", [("SAF.DOP", "used a prohibited substance"), ("SAN.BAN", "banned for up to four years")], [], False),
            ("Ground regulations", "Spectators who run onto the field will be removed by stewards.", [], [("SAF", "Pitch invasion", "Spectators who run onto the field will be removed by stewards")], False),
            ("Preface", "The Laws of Cricket are maintained by the Marylebone Cricket Club.", [], [], True),
        ]),
    ],
    "surprise": [
        ("rugby-laws", "Rugby Union Laws", [
            ("Law 8 - Scoring", "A try is scored when an attacking player grounds the ball in the opponents' in-goal area.", [("SCO.GOAL", "A try is scored")], [], False),
            ("Law 8 - Scoring", "A try is worth five points and a conversion is worth two points.", [("SCO.VAL", "A try is worth five points")], [], False),
            ("Law 5 - Time", "A match lasts 80 minutes, divided into two halves of 40 minutes.", [("TIM.LEN", "A match lasts 80 minutes")], [], False),
            ("Law 9 - Foul play", "A tackle above the line of the shoulders is dangerous play.", [("FOU.CON", "A tackle above the line of the shoulders")], [], False),
            ("Law 9 - Foul play", "A player who is shown a yellow card is sent to the sin bin for ten minutes.", [("SAN.CAU", "shown a yellow card"), ("SAN.TMP", "sent to the sin bin for ten minutes")], [], False),
            ("Law 18 - Touch and lineout", "When the ball goes into touch, play restarts with a lineout.", [("RST.TI", "play restarts with a lineout")], [], False),
            ("Law 6 - Match officials", "The television match official may be consulted to check whether a try was scored.", [("OFF.VID", "The television match official may be consulted")], [], False),
            ("Law 4 - Players' clothing", "All players must wear a mouthguard.", [("EQP.PRO", "must wear a mouthguard")], [], False),
            ("Law 3 - Team", "A player with a head injury must leave the field for a head injury assessment.", [("SAF.INJ", "must leave the field for a head injury assessment")], [], False),
        ]),
        ("hockey-rules", "Hockey Rules", [
            ("Rule 13 - Penalties", "A penalty stroke is awarded for a deliberate foul inside the circle.", [("RST.PEN", "A penalty stroke is awarded")], [], False),
            ("Rule 2 - Composition of teams", "Each team may have no more than eleven players on the field at the same time.", [("PLY.NUM", "no more than eleven players on the field")], [], False),
            ("Rule 4 - Equipment", "Sticks must have a flat face on the left-hand side only.", [("EQP.RAC", "Sticks must have a flat face")], [], False),
            ("Rule 14 - Personal penalties", "A green card suspends a player for two minutes of playing time.", [("SAN.TMP", "suspends a player for two minutes")], [], False),
        ]),
        ("volleyball-rules", "Volleyball Rules", [
            ("Rule 6 - To score a point", "A set is won by the first team to score 25 points with a lead of at least two points.", [("SCO.RES", "won by the first team to score 25 points")], [], False),
            ("Rule 15 - Interruptions", "Each team may request a maximum of two timeouts per set, each lasting 30 seconds.", [("TIM.OUT", "request a maximum of two timeouts per set")], [], False),
            ("Rule 2 - Net and posts", "The net is placed 2.43 metres high for men.", [("FLD.GOA", "The net is placed 2.43 metres high")], [], False),
            ("Rule 4 - Teams", "Players must wear numbered shirts of the same colour as their teammates.", [("EQP.KIT", "wear numbered shirts of the same colour")], [], False),
            ("Rule 5 - Team leaders", "Coaches must remain within the designated coaching zone during play.", [], [("PLY", "Coaching zone", "must remain within the designated coaching zone")], False),
            ("Foreword", "This edition replaces all previous editions of the rules.", [], [], True),
        ]),
    ],
}

PREFIX = {"dev": "dev-sp", "heldout": "ho-sp", "surprise": "sur-sp"}


def surprise_codes() -> dict[str, str]:
    """Re-code the same concepts as numbered IDs (e.g. SCO.RES.TIE -> 10-03-01) for the CSV taxonomy."""
    codes: dict[str, str] = {}
    counters: dict[str | None, int] = {}
    for tid, _, _, _, parent in TERMS:
        counters[parent] = counters.get(parent, 0) + 1
        n = counters[parent]
        codes[tid] = f"{n * 10}" if parent is None else f"{codes[parent]}-{n:02d}"
    return codes


def kind(tags: list, news: list, abstain: bool) -> str:
    if abstain:
        return "abstain"
    if news:
        return "new_plus_tag" if tags else "new_novel"
    return "single" if len(tags) == 1 else "multi"


def check(split: str, docs: list, ids: set[str], labels: set[str]) -> None:
    for _, _, items in docs:
        for _, text, tags, news, abstain in items:
            for tid, ev in tags:
                assert tid in ids, f"{split}: unknown term {tid}"
                assert ev in text, f"{split}: evidence not in text: {ev!r}"
            for parent, label, ev in news:
                assert parent in ids, f"{split}: unknown parent {parent}"
                assert label.lower() not in labels, f"{split}: new term already exists: {label}"
                assert ev in text, f"{split}: evidence not in text: {ev!r}"
            assert not (abstain and (tags or news)), f"{split}: abstain with answers: {text}"
            assert abstain or tags or news, f"{split}: no answer: {text}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sports")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = {t[0] for t in TERMS}
    labels = {t[1].lower() for t in TERMS}
    codes = surprise_codes()

    (out / "sports_taxonomy.json").write_text(json.dumps({"name": "sports-rules", "terms": [
        {"id": tid, "label": label, "definition": d, "synonyms": syn, "parent_id": p} for tid, label, d, syn, p in TERMS]}, indent=1))
    with (out / "sports_taxonomy.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["term_id", "preferred_label", "description", "alt_labels", "broader_id"])
        for tid, label, d, syn, p in TERMS:
            w.writerow([codes[tid], label, d, "|".join(syn), codes[p] if p else ""])

    manifest = {"splits": {}}
    for split, docs in DOCS.items():
        check(split, docs, ids, labels)
        remap = codes if split == "surprise" else {t: t for t in ids}
        provs, gold, n = [], [], 0
        for doc_id, root, items in docs:
            prev = ""
            for section, text, tags, news, abstain in items:
                pid = f"{PREFIX[split]}-{n:03d}"
                n += 1
                provs.append({"provision_id": pid, "doc_id": doc_id, "text": text, "heading_path": [root, section],
                              "previous_provision": prev})
                gold.append({"provision_id": pid, "kind": kind(tags, news, abstain), "abstain": abstain,
                             "tags": [{"term_id": remap[t], "evidence": ev} for t, ev in tags],
                             "new_terms": [{"parent_id": remap[p], "label_hint": lbl, "evidence": ev} for p, lbl, ev in news]})
                prev = text
        (out / f"{split}.provisions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in provs))
        (out / f"{split}.gold.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gold))
        manifest["splits"][split] = {"provisions": f"{split}.provisions.jsonl", "gold": f"{split}.gold.jsonl",
                                     "taxonomy": "sports_taxonomy.csv" if split == "surprise" else "sports_taxonomy.json"}
        print(f"{split:>9}: {len(provs)} provisions from {len(docs)} documents")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"taxonomy: {len(TERMS)} terms (JSON with readable IDs; CSV with numbered IDs for surprise) -> {out}")


if __name__ == "__main__":
    main()
