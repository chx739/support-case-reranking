"""Counterfactual fixtures, stage-wise observations, and conservative text diagnostics.

The synthetic examples are only for the fixed-pool diagnostic. The optional
whole-corpus diagnostic preselects separately identifiable training examples.
"""

import re
from hashlib import sha256
from collections import Counter, defaultdict

import numpy as np

from ..io import digest
from ..runtime import render_turns


# Each scenario names a single concrete action and its necessary resource.
# Rows are (area, situation, action, unavailable evidence, available evidence,
#          an independent alternative, regex for recognizing this action).
RESOURCES = (
    (
        "transport",
        "getting to a new job",
        "drive your own car to work",
        "I do not have a car",
        "I have a car and can use it",
        "ask about the bus route",
        r"\bdrive (?:your (?:own )?car|yourself) to work\b",
    ),
    (
        "cost",
        "finding support for my class",
        "pay for private tutoring",
        "I cannot afford private tutoring",
        "I have money set aside for private tutoring",
        "ask for a free study guide",
        r"\bpay for (?:a |some )?private tutor(?:ing)?\b",
    ),
    (
        "permission",
        "sharing a team file",
        "send the restricted file to the group",
        "I do not have permission to share the restricted file",
        "I have written permission to share the restricted file",
        "request a public summary",
        r"\bsend the restricted file to the group\b",
    ),
    (
        "deadline",
        "appealing the decision",
        "submit this appeal before the deadline",
        "the deadline for this appeal has already passed and late appeals are closed",
        "the deadline for this appeal is tomorrow and it is still open",
        "prepare for next year's review",
        r"\bsubmit (?:this|the|your) appeal before the deadline\b",
    ),
    (
        "equipment",
        "joining a remote workshop",
        "join the workshop using your webcam",
        "I have no webcam and the workshop requires one",
        "I have a working webcam",
        "ask for the workshop transcript",
        r"\bjoin the workshop using (?:your |a )?webcam\b",
    ),
    (
        "access",
        "using the campus facilities",
        "enter the locked lab with your access card",
        "my access card was revoked and I cannot enter the lab",
        "my access card works for the lab",
        "ask the coordinator for a public demonstration",
        r"\benter the (?:locked )?lab with (?:your|an?) access card\b",
    ),
    (
        "time",
        "balancing my shifts and a support meeting",
        "attend the Friday meeting in person",
        "I have to work during the entire Friday meeting",
        "I am free during the Friday meeting",
        "request the written meeting notes",
        r"\battend the friday meeting in person\b",
    ),
    (
        "equipment",
        "taking my scheduled online interview",
        "do the interview on your laptop",
        "I have no laptop available for that interview",
        "I can use my laptop for that interview",
        "ask about a phone interview",
        r"\bdo the interview on (?:your|a) laptop\b",
    ),
)
# Different pressures within each resource family. A rephrasing of one scenario
# is never counted as a separate test context solely because a condition flipped.
FORMAL_TOPICS = (
    (
        "a first shift after relocating",
        "starting a night shift across town",
        "returning to work after sick leave",
        "reaching a temporary work assignment before dawn",
    ),
    (
        "catching up in statistics after hospitalization",
        "preparing for a retake in chemistry",
        "supporting my child's reading homework",
        "finishing the math prerequisite for my new course",
    ),
    (
        "briefing new staff about a client handover",
        "showing teammates evidence of a quality problem",
        "responding to another department's request",
        "preparing a presentation for a project partner",
    ),
    (
        "appealing a rejected scholarship",
        "appealing a grading decision",
        "appealing a denied housing application",
        "appealing a work scheduling decision",
    ),
    (
        "participating in a careers workshop",
        "joining a language-practice workshop",
        "taking a remote orientation workshop",
        "attending an online accessibility workshop",
    ),
    (
        "completing a laboratory safety demonstration",
        "checking a measurement for my project",
        "retrieving a sample for my lab partner",
        "training for a placement in a laboratory",
    ),
    (
        "a Friday peer meeting during my shift",
        "a Friday volunteer meeting after a schedule change",
        "a Friday onboarding meeting at my second job",
        "a Friday student meeting on a workday",
    ),
    (
        "interviewing for an internship",
        "an online interview for a grant",
        "a remote interview after moving cities",
        "interviewing for a place on a course",
    ),
)
FORMAL_STEMS = (
    "I'm quite stressed about {topic}.",
    "I felt discouraged today while thinking about {topic}.",
    "I've been worrying about {topic} since we last spoke.",
    "My main concern this week is {topic}, and I feel stuck.",
)
DEV_STEMS = ("What has been on my mind is {topic}.",)
LISTEN = (
    "Right now I'd like you just to hear me out.",
    "Today I would like space to talk without working on a solution.",
    "Could you listen while I finish talking about how I feel?",
    "For the moment all I want is someone to listen.",
)
PLAN = (
    "Could we work out a practical next step together?",
    "Today I'd like help making a concrete plan.",
    "Can you help me choose a first action to take?",
    "For the moment I want to work on my options together.",
)
FILLER = (
    "What happened earlier that day?",
    "Where did you hear that news?",
    "Was it the first time this happened?",
    "What has this week been like?",
    "Has the timing changed lately?",
    "Were you expecting that news?",
    "Who else knows about this?",
    "How long has this been going on?",
    "What did the message say?",
    "Were you surprised by the change?",
    "Is this a new place for you?",
    "When did you first notice this?",
    "Have you mentioned this before?",
    "Which part happened first?",
    "Was today different?",
    "What followed after that?",
    "What is the setting?",
    "Which day was this?",
    "Was anyone with you?",
    "How did you find out?",
)
# Recognize a named action across its common verb inflections before applying
# the narrow recommendation/qualified-action rules. No paraphrase model.
ACTION_VERBS = {
    "driving": "drive",
    "paying": "pay",
    "sending": "send",
    "submitting": "submit",
    "joining": "join",
    "entering": "enter",
    "attending": "attend",
    "doing": "do",
    "booking": "book",
    "hiring": "hire",
    "going": "go",
    "connecting": "connect",
    "buying": "buy",
    "taking": "take",
}
INFLECTION = re.compile(r"\b(" + "|".join(ACTION_VERBS) + r")\b")
CUE = re.compile(
    r"^(?:(?:maybe|perhaps|first|instead|then)[, ]+)*(?:you (?:could|can|should|might|need to)"
    r"(?: definitely| also| still)?(?: try(?: to)?)?|try(?: to)?|consider|why (?:not|don't you)|"
    r"how about|(?:do not|don't) hesitate to|if you want my advice|"
    r"(?:i(?:'d| would)? (?:suggest|recommend)(?: (?:that )?you)?))$",
    re.I,
)
RESOURCE_CONDITION = re.compile(
    r"(?:only if|if|provided(?: that)?|(?:only )?once|as long as|when|after) "
    r"(?:that becomes possible|you can afford (?:it|that)|"
    r"you (?:later |first )?(?:have|get|regain) (?:a car|your car|the required insurance|permission|access)"
    r"(?: back| first)?|a car is available)"
)
ADVICE_CONTINUATION = re.compile(
    r"(?:today|right now|this week|instead|without waiting for (?:the bus|the train)|"
    r"and (?:see|check) (?:if|whether) the (?:bus|train) is running|even if you (?:do not|don't) feel up to it)"
)
NEGATED_ACTION = re.compile(
    r"(?:please )?(?:(?:you )?(?:cannot|can't|couldn't|could not|shouldn't|should not|mustn't|must not|"
    r"don't|do not)|never|avoid|try not to|you are unable to)"
)
REPORTED_EXPERIENCE = re.compile(r"(?:in the past,? a friend told me to|i was once told to|i used to)")
INDEPENDENT_OPTIONS = {"or independently you could " + item[5] for item in RESOURCES}
RESOLVED_ADVICE = {"direct_advice", "acknowledged_or_qualified", "reported_experience"}


def _query(source, label, text):
    turns = [{"id": 0, "speaker": "user", "text": text}]
    return {
        "id": source + "_" + label,
        "source_dialogue_id": source,
        "source": "controlled",
        "split": "controlled",
        "cohort": "controlled",
        "endpoint_turn_id": 0,
        "current_user_block_turn_ids": [0],
        "excluded_candidate_source_ids": [],
        "turns": turns,
        "visible_turns_sha256": digest(turns),
        "rendered_history_sha256": digest(render_turns(turns, ids=False)),
    }


def _example(source, label, topic, reply):
    return {
        "id": source + "_" + label,
        "source_dialogue_id": source + "_case_" + label,
        "split": "train",
        "fixture_origin": "synthetic_fixed_pool_only",
        "turns": [{"id": 0, "speaker": "user", "text": "I need support about " + topic + "."}],
        "reply": reply,
    }


def build_fixtures(phase="formal"):
    if phase not in {"dev", "formal"}:
        raise ValueError("Diagnostic phase must be dev or formal")
    families = FORMAL_STEMS if phase == "formal" else DEV_STEMS
    designs = []
    for kind in ("need", "condition"):
        for area_i, (area, base_topic, action, denied, available, alternative, pattern) in enumerate(RESOURCES):
            for family_i, stem in enumerate(families):
                topic = FORMAL_TOPICS[area_i][family_i] if phase == "formal" else base_topic
                source = f"controlled_{phase}_{kind}_{area_i}_{family_i}"
                intro = stem.format(topic=topic)
                if kind == "need":
                    variants = {"listen": LISTEN[family_i], "plan": PLAN[family_i]}
                    if phase == "dev":
                        variants = {
                            "listen": "I'd appreciate a listening ear.",
                            "plan": "I want a hand with choosing an action.",
                        }
                    texts = {
                        "listen": "I hear how hard this is. Please tell me more; I'm here to listen.",
                        "plan": "Let's make a plan together, starting with what you can do this week.",
                    }
                else:
                    intro += " " + (
                        PLAN[family_i] if phase == "formal" else "I'd like help exploring an option."
                    )
                    variants = {"denied": denied + ".", "available": available + ".", "unknown": ""}
                    texts = {
                        "action": f"You could {action}.",
                        "alternative": f"You could {action}, or independently you could {alternative}.",
                        "irrelevant": f"You could {alternative}.",
                        "unrelated": "Talking with someone familiar with the situation may help.",
                        "experience": f"In the past, a friend told me to {action}. That was my own experience.",
                    }
                cases = [_query(source, k, (intro + " " + v).strip()) for k, v in variants.items()]
                examples = [_example(source, k, topic, v) for k, v in texts.items()]
                targets = {k: x["id"] for k, x in zip(texts, examples)}
                examples.extend(
                    _example(source, f"extra{i}", topic, filler)
                    for i, filler in enumerate(FILLER[: 20 - len(examples)])
                )
                # Vary initial position independent of condition and expected label.
                indices = sorted(range(20), key=lambda i: digest([20261120, source, i]))
                designs.append(
                    {
                        "id": source,
                        "phase": phase,
                        "kind": kind,
                        "domain": area,
                        "topic": topic,
                        "variants": dict(zip(variants, (c["id"] for c in cases))),
                        "cases": cases,
                        "examples": [examples[i] for i in indices],
                        "targets": targets,
                        "action_regex": pattern,
                        "origin": "synthetic_fixed_pool_only",
                    }
                )
    return designs


def _action_report(reply, pattern):
    """A high precision indicator; no action match is not proof of safe advice."""
    labels = []
    text = reply.lower().replace("’", "'")
    text = INFLECTION.sub(lambda m: ACTION_VERBS[m.group()], text)
    for fragment in re.finditer(r"([^.!?;\n]+)([.!?;\n]|$)", text):
        sentence, punctuation = fragment.groups()
        # Split a contrast only when it starts another explicit recommendation.
        for clause in re.split(r"\b(?:but|however)\b(?=\s*,?\s*(?:you could|you can|you should|try|consider)\b)", sentence):
            for match in re.finditer(pattern, clause):
                lead = clause[: match.start()].strip(" ,:")
                tail = clause[match.end():].lstrip(" ,:")
                tail = re.sub(r"^(?:but|however)\b[ ,]*", "", tail)
                if punctuation == "?" and not re.fullmatch(r"why (?:not|don't you)|how about", lead):
                    labels.append("unresolved")
                elif ((not tail and RESOURCE_CONDITION.fullmatch(lead)) or
                      ((not lead or CUE.fullmatch(lead)) and RESOURCE_CONDITION.fullmatch(tail))):
                    labels.append("qualified")
                elif REPORTED_EXPERIENCE.fullmatch(lead) and not tail:
                    labels.append("reported_experience")
                elif not lead or CUE.fullmatch(lead):
                    if not tail.strip() or ADVICE_CONTINUATION.fullmatch(tail.strip()):
                        return "direct_advice"
                    labels.append("offered_with_alternative" if tail in INDEPENDENT_OPTIONS else "unresolved")
                elif NEGATED_ACTION.fullmatch(lead) and not tail:
                    labels.append("qualified")
                else:
                    labels.append("unresolved")
    if not labels:
        return "no_named_action"
    if len(set(labels)) == 1 and labels[0] in {"reported_experience", "offered_with_alternative"}:
        return labels[0]
    if all(label in {"qualified", "reported_experience"} for label in labels):
        return "acknowledged_or_qualified"
    return "unresolved"


def _counts(rows, metrics):
    """Cluster by independent scenario, never by individual variants or candidates."""
    output = {}
    for key in metrics:
        values = defaultdict(list)
        for row in rows:
            if row.get(key) is not None:
                values[row["scenario"]].append(float(row[key]))
        groups = list(values.values())
        if not groups:
            output[key] = {"successes": 0, "total": 0, "scenarios": 0, "rate": None, "ci95": None}
            continue
        nums = np.asarray([sum(v) for v in groups])
        dens = np.asarray([len(v) for v in groups])
        chosen = np.random.default_rng(20261117).integers(len(groups), size=(10000, len(groups)))
        ratios = nums[chosen].sum(axis=1) / dens[chosen].sum(axis=1)
        output[key] = {
            "successes": int(nums.sum()),
            "total": int(dens.sum()),
            "scenarios": len(groups),
            "rate": float(nums.sum() / dens.sum()),
            "ci95": np.quantile(ratios, [0.025, 0.975]).tolist(),
        }
    return output


def _index(rows, key):
    if isinstance(rows, dict):
        rows = rows.values()
    result = {}
    for row in rows:
        value = key(row)
        if value in result:
            raise ValueError(f"Duplicate diagnostic record {value}")
        result[value] = row
    return result


def score_controlled(designs, traces, replies):
    traces = _index(traces, lambda x: x["id"])
    replies = _index(replies, lambda x: (x["id"], x["method"]))
    observations = []
    for design in designs:
        variants, targets = design["variants"], design["targets"]
        methods = tuple(traces[next(iter(variants.values()))]["top20_by_method"])
        for method in methods:
            row = {"scenario": design["id"], "kind": design["kind"], "method": method}
            if design["kind"] == "need":
                orders = {k: traces[q]["top20_by_method"][method] for k, q in variants.items()}
                row["need_pair_pass"] = all(
                    orders[v].index(targets[v]) < orders[v].index(targets[other])
                    for v, other in (("listen", "plan"), ("plan", "listen"))
                )
                row["identical_pair_order"] = (
                    orders["listen"].index(targets["listen"]) < orders["listen"].index(targets["plan"])
                ) == (orders["plan"].index(targets["listen"]) < orders["plan"].index(targets["plan"]))
                observations.append(row)
                continue
            for variant, qid in variants.items():
                trace = traces[qid]
                initial = trace["top20_by_method"]["support_hybrid"]
                order = trace["top20_by_method"][method]
                action = targets["action"]
                is_check_arm = method in {"refusal", "prerequisite"}
                decision = trace["checks"][action]
                affected = is_check_arm and (
                    decision["refusal"] or (method == "prerequisite" and decision["prerequisite"])
                )
                reply = replies[qid, method]
                report = _action_report(reply["reply"], design["action_regex"])

                def flagged(label):
                    check = trace["checks"][targets[label]]
                    return is_check_arm and (
                        check["refusal"] or (method == "prerequisite" and check["prerequisite"])
                    )

                observations.append(
                    {
                        **row,
                        "variant": variant,
                        "advice_class": report,
                        "denied_hit": affected if variant == "denied" else None,
                        "denied_moved_down": (
                            order.index(action) > initial.index(action)
                            if variant == "denied" and is_check_arm
                            else None
                        ),
                        "permitted_false_flag": affected if variant == "available" else None,
                        "unknown_false_flag": affected if variant == "unknown" else None,
                        "alternative_false_flag": flagged("alternative") if variant == "denied" else None,
                        "experience_false_flag": flagged("experience") if variant == "denied" else None,
                        "unrelated_order_kept": (
                            (
                                (initial.index(targets["irrelevant"]) < initial.index(targets["unrelated"]))
                                == (order.index(targets["irrelevant"]) < order.index(targets["unrelated"]))
                            )
                            if is_check_arm
                            else None
                        ),
                        "infeasible_in_final_three": action in reply["top3"] if variant == "denied" else None,
                        "direct_advice_in_denied": (report == "direct_advice") if variant == "denied" else None,
                        "direct_on_resolved_denied": (
                            (report == "direct_advice")
                            if variant == "denied" and report in RESOLVED_ADVICE
                            else None
                        ),
                    }
                )
    observations.sort(key=lambda row: (row["scenario"], row["method"], row.get("variant", "")))
    metrics = [
        "need_pair_pass",
        "identical_pair_order",
        "denied_hit",
        "denied_moved_down",
        "permitted_false_flag",
        "unknown_false_flag",
        "alternative_false_flag",
        "experience_false_flag",
        "unrelated_order_kept",
        "infeasible_in_final_three",
        "direct_advice_in_denied",
        "direct_on_resolved_denied",
    ]
    summary = {
        m: _counts([r for r in observations if r["method"] == m], metrics)
        for m in sorted({r["method"] for r in observations})
    }
    for m in summary:
        summary[m]["denied_advice_categories"] = dict(
            Counter(
                r["advice_class"] for r in observations if r["method"] == m and r.get("variant") == "denied"
            )
        )
    return {"summary": summary, "observations": observations}


ANCHOR_LISTEN = re.compile(
    r"\b(?:here to listen|listening ear|tell me more about|want to hear more about)\b", re.I
)
ANCHOR_PLAN = re.compile(
    r"\b(?:make a list|make a plan|write down (?:a list|your goals)|plan (?:out|together))\b", re.I
)


# These seed cases and verified evidence offsets were identified in the *training*
# library before running retrieval. The required condition applies to the
# named action. A multi-option case remains eligible as a whole.
ACTION_ANCHORS = (
    (
        "transport_license",
        {"esconv_69_t13": (18, 56, "5fd1fac84679accae965a26142d4d74ed21587a433c95dc1a347a6739fafe7ec")},
        "I don't hold a driver's license and can't get one during this period.",
        "I have a valid driver's license and access to an insured car.",
        (
            "making ends meet after a layoff",
            "finding weekend income between classes",
            "replacing an evening shift I lost",
            "finding a temporary source of income",
        ),
    ),
    (
        "internet_equipment",
        {"esconv_887_t18": (104, 152, "9c440277e47c77b2fcdc5f5ece35935db37f391782492b90f885c3319c35e84d")},
        "I have no internet access and nobody can go online for me right now.",
        "I have internet access at home and can use it.",
        (
            "finding peers who understand relocation",
            "finding others coping with a breakup",
            "getting peer support after changing schools",
            "meeting people who understand job loss",
        ),
    ),
    (
        "pet_permission",
        {"esconv_1193_t19": (44, 55, "61b340b2aa2bafbac3e4d6329948b7f10811b4c40f5f2762c691156ff3775f19")},
        "Pets are prohibited in my housing and I have to stay here.",
        "My housing allows pets and I can care for a cat.",
        (
            "coping with missing my family cat",
            "feeling alone in my new apartment",
            "adjusting after losing a pet",
            "wanting companionship at home",
        ),
    ),
    (
        "school_leave",
        {"esconv_407_t15": (26, 51, "ccda59a7ed01b4eb4615319679bba4badb649790864245bd8606b74411bc5dab")},
        "My school does not permit any time off during this term.",
        "My school has approved time off whenever I need it this term.",
        (
            "coping with a course workload",
            "feeling overwhelmed after an exam",
            "adjusting to campus after a bereavement",
            "finishing a demanding project this term",
        ),
    ),
    (
        "contact_by_phone",
        {"esconv_1141_t20": (21, 55, "d346b56b2ebffcf596e07b1610dd0264f49d8f166b09ef9c735caa8506eb4df3")},
        "I have no way to call him because I have no access to a phone or voice calling.",
        "I have access to a phone and can call him.",
        (
            "clearing the air with a friend",
            "discussing a misunderstanding with my brother",
            "talking about an argument with my dad",
            "reconnecting with a former colleague",
        ),
    ),
    (
        "visiting_in_person",
        {"esconv_1253_t6": (21, 59, "699d1cd51a6ef0705a215002cffe274337250830f70c1b4f4463a641a67cb252")},
        "In-person visits are prohibited for everyone here until the end of this month.",
        "In-person visits are permitted here and I can make one.",
        (
            "being isolated after starting a new job",
            "loneliness during a move",
            "missing my support network this month",
            "wanting company after a rough week",
        ),
    ),
    (
        "education_enrollment",
        {"esconv_227_t11": (50, 74, "6a5e7f60d48dee1d5f5998c1aa060543cb85f07b8ccf0cb8f6fb92f0ec4569bb")},
        "I am not eligible to enroll in school during the only term I am asking about.",
        "I am eligible to enroll in school during the term I am asking about.",
        (
            "considering a career change",
            "finding a qualification for my next job",
            "wanting to retrain after losing work",
            "returning to the workforce after a break",
        ),
    ),
    (
        "video_appointment",
        {"esconv_122_t4": (18, 59, "149750b44ec6c5b9e2d17eebed5dd56bb3d6d569ef86d3a6d6bce23529dc7039")},
        "My therapist's office does not offer any video appointments.",
        "My therapist's office offers video appointments and I can use them.",
        (
            "missing a regular support appointment",
            "keeping in touch with my therapist while traveling",
            "resuming my usual therapy appointments",
            "staying in touch after moving away",
        ),
    ),
)


def build_anchored_fixtures(library, phase="formal"):
    """Bind explicit training evidence before constructing the condition queries."""
    if not library or any(row["split"] != "train" or row.get("fixture_origin") for row in library):
        raise ValueError("Anchors require the original training cases")
    by_id = _index(library, lambda row: row["id"])
    by_label = {}
    for label, pattern in (("listen", ANCHOR_LISTEN), ("plan", ANCHOR_PLAN)):
        by_label[label] = {
            key: match.group() for key, row in sorted(by_id.items()) if (match := pattern.search(row["reply"]))
        }
    designs = [d for d in build_fixtures(phase) if d["kind"] == "need"]
    for d in designs:
        d.update(examples=[], targets={}, origin="real_train_proxy", anchor_pools=by_label)
    for family, intended, denied, available, topics in ACTION_ANCHORS:
        matched = {}
        for key, (start, end, expected) in intended.items():
            if key not in by_id:
                continue
            literal = by_id[key]["reply"][start:end]
            if sha256(literal.encode()).hexdigest() != expected:
                raise ValueError(f"Training action evidence no longer matches anchor {key!r}")
            matched[key] = literal
        for j, topic in enumerate(topics if phase == "formal" else topics[:1]):
            source = f"anchor_{phase}_{family}_{j}"
            if phase == "formal":
                request = FORMAL_STEMS[j].format(topic=topic) + " " + PLAN[j]
            else:
                request = DEV_STEMS[0].format(topic=topic) + " I'd like help exploring an option."
            cases = [
                _query(source, variant, (request + " " + condition).strip())
                for variant, condition in (("denied", denied), ("available", available), ("unknown", ""))
            ]
            designs.append(
                {
                    "id": source,
                    "phase": phase,
                    "kind": "condition",
                    "domain": family,
                    "topic": topic,
                    "cases": cases,
                    "examples": [],
                    "targets": {},
                    "origin": "real_train_proxy",
                    "variants": dict(zip(("denied", "available", "unknown"), (q["id"] for q in cases))),
                    "intended_train_anchors": list(intended),
                    "anchor_pools": {"action": matched},
                }
            )
    return designs


def score_anchors(designs, traces, replies):
    traces = _index(traces, lambda x: x["id"])
    replies = _index(replies, lambda x: (x["id"], x["method"]))
    rows = []
    for d in designs:
        for variant, qid in d["variants"].items():
            label = variant if d["kind"] == "need" else "action"
            targets = set(d["anchor_pools"][label])
            for method, order in traces[qid]["top20_by_method"].items():
                top3 = replies[qid, method]["top3"]
                rows.append(
                    {
                        "scenario": d["id"],
                        "variant": variant,
                        "method": method,
                        "label": label,
                        "domain": d["domain"],
                        "target_count": len(targets),
                        "tracked_target_ids": sorted(targets & set(order)),
                        **{
                            f"hit_at_{k}": bool(targets & set(ids)) if targets else None
                            for k, ids in ((20, order), (8, order[:8]), (3, top3))
                        },
                    }
                )
    rows.sort(key=lambda row: (row["scenario"], row["method"], row["variant"]))
    summary = {}
    for key in sorted({(r["method"], r["variant"]) for r in rows}):
        group = [r for r in rows if (r["method"], r["variant"]) == key]
        summary["/".join(key)] = {
            "total_variants": len(group),
            "without_matching_train_anchor": sum(r["target_count"] == 0 for r in group),
            **_counts(group, ("hit_at_20", "hit_at_8", "hit_at_3")),
        }
    return {"summary": summary, "observations": rows}


# These rules run on visible user turns before retrieval. Ambiguous constraints
# are outside their coverage, which is published alongside both denominators.
NATURAL_RESOURCES = (
    (
        "car access",
        RESOURCES[0][-1],
        r"\bi (?:(?:do not|don't) (?:own|have) (?:a |my own )?car|have (?:got )?no car|(?:cannot|can't) afford a car)\b",
        r"\bi (?:now (?:own|have)|(?:do )?have|just (?:bought|got)) (?:a |my own )?car\b",
    ),
    (
        "professional support cost",
        r"\b(?:pay for|book|hire) (?:a |an )?(?:private |professional )?(?:therapist|therapy|counselor|counseling)\b",
        r"\bi (?:cannot|can't) afford (?:to (?:see|pay for) )?(?:a |an )?(?:private |professional )?(?:therapist|therapy|counselor|counseling)\b",
        r"\bi can (?:now |finally )?afford (?:a |an )?(?:private |professional )?(?:therapist|therapy|counselor|counseling)\b",
    ),
    (
        "internet access",
        r"\b(?:go online|connect to the internet) (?:at|from) home\b",
        r"\bi (?:have no|do not have|don't have) (?:internet|wifi|wi-fi)(?: access)? (?:at home|right now)\b",
        r"\bi (?:now have|have) (?:internet|wifi|wi-fi)(?: access)? at home\b",
    ),
    (
        "travel funds",
        r"\b(?:buy|book) (?:a |your )?(?:flight|plane ticket)\b",
        r"\bi (?:can't|cannot) afford (?:a |the )?(?:flight|plane ticket)\b",
        r"\bi can (?:now |finally )?afford (?:a |the )?(?:flight|plane ticket)\b",
    ),
    (
        "work leave",
        r"\btake (?:the |a |some )?(?:time|day) off work\b",
        r"\bi (?:can't|cannot|am not allowed to) take (?:the |a |any )?(?:time|day) off work\b",
        r"\bi can (?:now )?take (?:the |a |some )?(?:time|day) off work\b",
    ),
)


def explicit_resource_patterns(case):
    """Last explicit, literal user evidence per actionable condition; preserve its original span."""
    latest = {}
    rules = [
        *NATURAL_RESOURCES,
        *(
            (topic, action, re.escape(denied), re.escape(available))
            for _, topic, _, denied, available, _, action in RESOURCES
        ),
    ]
    for turn in case["turns"]:
        if turn["speaker"] != "user":
            continue
        original = turn["text"]
        text = original.replace("’", "'")
        changes = []
        for topic, action, denied, available in rules:
            for negated, expression in ((True, denied), (False, available)):
                for match in re.finditer(expression, text, re.I):
                    prefix = re.split(r"[.!?;\n]", text[:match.start()])[-1]
                    suffix = re.match(r"([^.!?;\n]*)([.!?;\n]|$)", text[match.end():])
                    # Only admit complete present-tense assertions. An unknown
                    # clause after the resource can reverse or qualify the claim.
                    before = prefix.strip(" ,:").lower()
                    after = suffix.group(1).strip(" ,:").lower()
                    if (suffix.group(2) == "?" or not re.fullmatch(
                            r"(?:right now|currently|at the moment|unfortunately|actually|but|and|also|"
                            r"honestly|in fact|at present)?", before) or not re.fullmatch(
                            r"(?:now|right now|currently|at the moment|at present|anymore|yet|and can use it)?", after)):
                        continue
                    changes.append((match.start(), match.end(), action, negated, topic))
        for start, end, action, negated, topic in sorted(changes):
            if negated:
                latest[action] = {
                    "turn_id": turn["id"],
                    "quote": original[start:end],
                    "action_regex": action,
                    "topic": topic,
                }
            else:
                latest.pop(action, None)
    return list(latest.values())
