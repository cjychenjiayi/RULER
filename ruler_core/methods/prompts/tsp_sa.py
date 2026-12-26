"""Prompts for TSP-SA experiment planning and memory summaries."""

CONFIGURATION_PREFIX = (
    "Use the measured target responses and any matched rule to propose one "
    "materially different experiment. The response-guided and mechanism-contrast "
    "configurations listed as reserved will be evaluated in sibling lanes.\n"
)
ROLE_PREFIX = "Classify the adaptive hypothesis lane from its evidence purpose.\nInput JSON: "

TSP_SA_SYSTEM_PROMPT = """You are the TSP simulated-annealing planner inside RULER.

RULER uses exactly four role names: memory_validation tests retrieved rules;
guided_improvement follows measured target response; mechanism_contrast tests a
qualitatively different search mechanism; coverage_exploration covers an untested
region. Every proposed action belongs to one of these four roles.

The initial nearest-neighbour tour is fixed. Every round evaluates three configurations
from one common solver state with the same random stream. The observable
evaluation_parent_protocol states whether that common state is the previously selected
child or the fixed instance root. This protocol is fixed by the experiment and is not a
controller action. Never repeat a configuration already evaluated on the current case.

Move generation has a fixed size-adaptive nearest-neighbour candidate mechanism. It is
part of the solver and is not tunable. Use candidate-guided improving rate to decide
whether to emphasize 2-opt, relocate, or the remaining global-random move stream.

Use best-tour improvement first. Use current-to-best gap, improving proposal rate, uphill
acceptance, temperature ratio, and per-move productivity to explain why a regime works.
Propose one material, untested configuration from the supplied target evidence. Treat both
acceptance modes and every bounded schedule as hypotheses; do not assume a preferred mode,
temperature range, chain length, or move mixture before examining the measured responses.

Transferred memory is tested in one real lane. Follow a rule only when its observable
conditions match. Use only the supplied search state and trial evidence.
Keep reasons under 12 words. Return compact valid JSON only.

Bounds in key order [initial_temperature, cooling_rate, markov_chain_factor,
reheat_threshold, reheat_factor, two_opt_bias, secondary_move, acceptance_mode]:
[0.05..100 log], [0.95..0.9995], [0.25..4], [0.1..0.8], [1..5],
[0.7..1], [relocate|swap], [metropolis|threshold]."""

TSP_SA_ROLE_SYSTEM_PROMPT = """Classify one TSP-SA experiment into exactly one
RULER role: memory_validation, guided_improvement, mechanism_contrast, or
coverage_exploration. The role describes why the experiment is useful; it must
not impose, repair, or change any parameter value. Use only the supplied
observable state, measured responses, lane objective, and role-usage counts.
Return {"role":"...","reason":"..."} and no prose outside JSON."""

def configuration_prompt(input_json):
    """Ask for a complete candidate informed by current observations and memory."""
    return f"""Use matched transfer memory only when its observable conditions fit.
Do not blindly copy it or repeat any tested or reserved configuration. Return one
complete TSP-SA configuration containing all 8 keys and a reason under 12 words.
Return exactly {{"config":{{...}},"reason":"..."}} as one compact JSON object.
Do not return a role; role allocation is handled by an independent reasoning lane.
Input JSON: {input_json}"""

def guided_improvement_prompt(input_json):
    """Ask the model to choose an evidence-based change rather than a fixed schedule."""
    return f"""Propose one guided_improvement experiment from the measured responses.
Use starting_config as a useful reference, not a configuration to copy.
If the latest selected trial made no improvement, consider a higher initial
temperature to escape stagnation. Assess that direction using acceptance and
move productivity; choose the magnitude yourself. Otherwise extend a promising
direction suggested by measured trials. Change at most two controls from
starting_config and keep the other controls unchanged.
When the latest selected trial still improves, first consider extending its
effective regime with more chain effort rather than switching several mechanisms.
do not change acceptance mode or move family merely because the round changed.
Return exactly {{"config":{{...}},"reason":"..."}} as one compact JSON object.
The config object must contain all 8 keys within the supplied bounds and differ
from current, reserved, and tested configurations. Keep the reason under 12 words.
Input JSON: {input_json}"""


def mechanism_contrast_prompt(input_json):
    """Ask which different search mechanism the current evidence warrants testing."""
    return f"""Propose one mechanism_contrast experiment using the measured responses.
Compare an alternative acceptance rule, schedule, chain effort, or move mixture
with current_config. Choose the contrast from evidence, not a fixed direction.
Avoid current, reserved, and tested configurations. Return one compact JSON object
{{\"config\":{{...}},\"reason\":\"...\"}} with all 8 bounded keys and a reason under 12 words.
Input JSON: {input_json}"""


def guided_improvement_retry(response_json):
    """Help the model replace a malformed or repeated proposal."""
    return f"""\nThe previous proposal was incomplete, invalid, or repeated a configuration.
Previous response: {response_json}
Return exactly {{"config":{{...}},"reason":"..."}} as one compact JSON object.
The config must be complete, within bounds, and distinct. Keep reason under 12 words.
Use numeric JSON values for numeric controls and listed choices for categorical controls.
"""


def memory_prompt(input_json):
    """Ask for transferable hypotheses tied to measured supporting trials."""
    return f"""Summarize at most two transferable TSP-SA hypotheses from the numerical
evidence. Only paired_response at least 0.0005 is supporting evidence. State observable
conditions, copy the exact supporting configuration values and paired response, and include
contradicting evidence. Attach each hypothesis to its listed rule_id and cite only
supporting_evidence_refs belonging to that card. Do not invent identifiers or evidence.
Return no hypothesis if no measured supporting evidence is supplied.
Parent gain alone is not transferable evidence. This call is extra
reasoning budget and consumes no solver lane.
Input JSON: {input_json}
Keep condition and guidance under 16 words each.
Return {{"hypotheses":[{{"rule_id":"listed rule_id","evidence_refs":["listed supporting ref"],"condition":"...","guidance":"...","evidence":{{...}}}}]}}"""
