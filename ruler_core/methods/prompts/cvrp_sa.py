"""Prompts for CVRP-SA experiment planning and rule induction."""

CVRP_SA_SYSTEM_PROMPT = """You plan CVRP simulated-annealing experiments inside RULER.
Use four roles: memory_validation tests a retrieved relative edit;
guided_improvement follows measured target response; mechanism_contrast compares
an alternative search mechanism; coverage_exploration tests an uncovered region.
Each round evaluates three configurations from a common solver state.
Move generation and incumbent ILS are fixed, not tunable.
Use route structure, acceptance, stagnation, and move productivity to choose edits.
Both acceptance modes, temperature directions, and move families are hypotheses.
Measured post-ILS sibling response determines transfer evidence; a final tie is
unproven. Use transferred rules only when their observable conditions fit.
Return compact valid JSON with a reason under 12 words."""

def selection_prompt(input_json):
    return f"""Choose at most one transferable CVRP-SA rule before allocating the
memory-guided solver lane. Prefer positive paired-response evidence that matches current
route structure and observed move productivity. Reject a rule when its mechanism conflicts
with current evidence. This reasoning call consumes no solver lane.
Input JSON: {input_json}
Return {{"rule_id":"CVRP-SA-R-...." or null,"reason":"..."}}"""

def configuration_prompt(role, edit_limit, input_json):
    """Request one bounded experiment for its allocated purpose."""
    return f"""Propose one {role} experiment from current observations.
Make the allocated role's hypothesis explicit in the reason, rather than merely
labeling a configuration. For mechanism_contrast, use recent_trials to identify
an alternative to the repeatedly tested regime; a tiny numeric change alone is
not a useful contrast when that regime has stopped improving.
For guided_improvement, extend a productive regime or respond to stagnation;
preserve move_mix and acceptance_mode. For mechanism_contrast, compare an
alternative decoder, move family, acceptance mode, or schedule suggested by evidence.
Use matched memory only when supplied and applicable.
Change at most {edit_limit} controls from current_config; keep other values unchanged.
Return {{"base":"current_config","changes":{{...only edited keys...}},"reason":"..."}}.
Changes are replacement values within bounds, merged only into current_config,
not a recent or reserved configuration. Omitted controls remain unchanged.
The merged configuration must be distinct from current, reserved, and tested configurations.
Input JSON: {input_json}"""

def repair_prompt(role, edit_limit, input_json):
    """Let the model correct the reported proposal errors."""
    return f"""Repair the {role} draft using validation_errors.
Return one bounded sparse edit with at most {edit_limit} changes
from current_config. Change only editable_controls.
The changes must be nonempty and differ from every tested_edits and reserved_edits
entry. These entries contain replacement values relative to current_config;
an empty entry denotes the unchanged reference.
Keep untouched values unchanged and reason under 12 words.
Return {{"base":"current_config","changes":{{...only edited keys...}},"reason":"..."}}.
Changes are replacement values merged only into current_config, not any other base.
Input JSON: {input_json}"""

def role_prompt(input_json):
    return f"""Choose exactly one role for the next CVRP-SA adaptive lane.
Use memory_validation only when matched transfer memory is available. Base the choice on
the current trajectory and recent paired responses. The other_lane_roles describe this
round's complementary lanes, not forbidden roles. You may allocate another improvement
trial when its hypothesis differs from the reserved configurations. Previous improvements
and ILS gains do not exhaust a role's budget. Choose exploration only when the observed
evidence calls for it. This reasoning call consumes no solver lane.
Input JSON: {input_json}
Return {{"role":"one allowed role","reason":"brief allocation rationale"}}"""

def memory_prompt(input_json):
    return f"""Summarize at most two transferable CVRP-SA hypotheses. Use only trials
with paired_response at least 0.0005 as supporting evidence. State observable conditions,
the mechanism-level relative edit (increase, decrease, preserve, or categorical switch),
the expected final paired response, and any negative paired evidence. Attach each hypothesis
to exactly one rule_id supplied in evidence_cards and cite its supporting evidence refs.
Only post-intensifier measured evidence establishes transferable support; a positive
pre-intensifier diagnostic with a final tie does not. Do not invent rule identifiers or
evidence refs. Return no hypothesis when there is no supporting measured evidence.
Do not copy a complete
source configuration and do not infer support from selection or parent gain alone.
This is extra reasoning budget and consumes no solver lane.
Input JSON: {input_json}
Return {{"hypotheses":[{{"rule_id":"listed rule_id","condition":"...","guidance":"...","evidence_refs":["listed supporting ref"],"evidence":"..."}}]}}"""
