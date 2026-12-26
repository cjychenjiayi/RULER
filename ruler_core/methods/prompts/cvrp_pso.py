"""Prompts for CVRP-PSO experiment planning and memory summaries."""

NO_THINK_PREFIX = "/no_think\n"
CVRP_PSO_RULER_SYSTEM_PROMPT = """You plan CVRP PSO+ILS experiments inside RULER.
Use four roles: memory_validation tests retrieved rules; guided_improvement
follows measured target response; mechanism_contrast compares search mechanisms;
coverage_exploration tests an uncovered region.
Each round evaluates an incumbent anchor and two proposed configurations.
Use population diversity, stagnation, particle motion, and measured responses.
Choose bounded values from evidence and avoid current, reserved, and tested
configurations. Return compact JSON with short reasons and predictions."""

CVRP_PSO_RULER_POLICY_SYSTEM_PROMPT = """Choose up to two retrieved hypotheses and
allocate two complementary CVRP-PSO experiments. Historical support makes a rule
worth testing; target-side measurements determine reuse. Select no rule when
independent exploration is more useful. Use only the supplied four role names.
Return one compact JSON object with brief reasons."""

CVRP_PSO_RULER_MEMORY_SYSTEM_PROMPT = """Summarize measured CVRP-PSO edit responses
into at most two transferable hypotheses. Cite exact evidence refs and select
parameters shared by the cited trials. The program grounds edits in those
measurements. State each hypothesis as a testable prediction. Return compact JSON."""


def joint_planning_prompt(input_json):
    """Ask which hypotheses and experiment purposes deserve the two trials."""
    return f"""Choose two complementary experiments using allowed_roles.
Reserve the second trial for independent coverage_exploration. For the first,
choose memory_validation, guided_improvement, or mechanism_contrast.
Positive paired_response and paired_population_response mean improvement;
negative values mean deterioration. Larger response deltas are better,
whereas lower best_cost and personal_best_mean_gap_ratio are better.
Rule IDs are the keys of candidate_rule_cards. With no candidates, return
independent search roles. memory_validation requires an actual candidate rule ID.
guided_improvement and mechanism_contrast may cite a retrieved rule when testing
its edits. coverage_exploration uses null and remains independent.
nearest_extrapolation denotes an untested transfer hypothesis, not validated reuse.
The anchor already evaluates current_config. When reference_satisfies_edits is
true, that rule's regime is already present; prefer another informative test
over a negligible within-range change unless local evidence motivates it.
At cold start, prefer testing a relevant supported rule when available; otherwise
choose two plausible, complementary search directions rather than repeating one.
With little target evidence, contrast global-best attraction with independent
particle search instead of merely increasing effort in both lanes.
Use recent changes and intensifier gains to revise particle motion or the ILS
move graph. ils_num_neighbours controls graph connectivity, not the iteration
budget: compare sparse and dense graphs when stalled, not just larger values.
Population improvement with unchanged best cost is exploratory evidence, not
objective improvement. When best cost stalls, test a different interaction
rather than repeatedly extending the same population-only rule.
Consider whether the ILS history and restart horizon fit the available probe
and commit iterations. A long history can prevent restart within a short phase.
coverage_exploration is independent exploration across the whole domain,
not a small refinement of the incumbent or a retrieved rule.
Input JSON: {input_json}
Return one JSON object with a lanes array of two objects. Each object contains
role, rule_id, and intent. Write a concrete search direction in intent.
Name the controls to change and whether to raise, lower, or switch them;
choose different combinations for the two experiments.
Choose directions feasible from current_config within parameter_bounds when supplied.
Use an actual candidate key when testing a retrieved rule, otherwise null.
Only role, rule_id, and intent are needed."""


def coverage_prompt(input_json, count):
    """Let the model choose a small experiment that extends measured domain coverage."""
    return f"""Use current_config as the reference. Choose {count} distinct controls
from untested_boundaries and one listed value for each. Keep other controls
unchanged. Choose a coherent combination for the current search state.
Input JSON: {input_json}
Return one JSON object with a changes map under the exact key "changes"."""


def configuration_prompt(lane_contract, input_json, *, cold_start=False, exploration=False, role=None):
    """Ask for one experiment serving the allocated hypothesis."""
    if exploration:
        return f"""Propose an independent experiment across the full configuration space.
Do not restrict the proposal to a small neighbourhood or two or three edits.
Choose a coherent combination across parameter groups, including categorical
choices. Use observed_value_ranges to identify alternatives not yet explored;
domain boundaries are allowed but are not automatically better.
The assigned direction is an exploration question, not a fixed parameter recipe.
{lane_contract}
Input JSON: {input_json}
Return one JSON object under the exact key "config", containing every
parameter from configuration_space with its bounded value."""
    edit_instruction = (
        "Design a complete, coherent initial configuration for the assigned direction. "
        "Choose all controls together; the reference is a starting point, not a restriction."
        if cold_start else
        "Normally change two or three interacting parameters together, keeping the other "
        "values fixed. Required rule edits take priority over this preferred edit count."
    )
    output_instruction = (
        'Return one JSON object under the exact key "config", containing every '
        'parameter from configuration_space with its bounded value.'
        if cold_start else
        'Return one JSON object with a changes map under the exact key "changes", '
        'containing two or three actual parameter names and their new values. '
        'Include more changes when required by the selected rule.'
    )
    if role == "mechanism_contrast" and not cold_start:
        edit_instruction = (
            "Change only the controls defining the assigned contrast; a single-control "
            "experiment is valid. Keep unrelated values at current_config."
        )
        output_instruction = (
            'Return one JSON object with a changes map under the exact key "changes", '
            'containing only the actual parameter names and values needed for this contrast.'
        )
    reference_instruction = (
        "Choose an initial configuration for the current state and assigned direction. "
        "When supplied, current_config is the evaluated parent reference for a rule test."
        if cold_start else
        "Use current_config as the evaluated parent reference. Edit this reference "
        "for one experiment in the assigned direction. Unchanged parameters are copied."
    )
    return f"""{reference_instruction}
Avoid reproducing any complete edit map listed in avoid_recent_edits.
{edit_instruction}
When recent_trials are supplied, use their edit responses to distinguish
productive changes from ties or regressions before choosing the next edit.
Positive paired_response and paired_population_response mean improvement;
negative values mean deterioration. Do not minimize these response deltas.
An ILS neighbourhood changes the move graph at the same iteration budget.
For a stalled search, contrast a sparse graph with the current graph while
holding unrelated controls fixed. For restart, compare max(50, 4 * ils_history_length)
with the available intensifier iterations; more history is not automatically better.
{lane_contract}
Follow required_edits when supplied. Choose bounded parameter values different
from the reference at the declared digits precision.
For a rule test, change at least one required parameter relative to current_config,
even when the reference is already inside the rule's ranges.
Input JSON: {input_json}
{output_instruction}"""


def memory_prompt(input_json):
    """Request conditional hypotheses grounded in the supplied trial references."""
    return f"""Summarize at most two hypotheses from the supplied evidence.
Choose one to three interacting parameters per hypothesis, not a complete configuration.
Positive comparative_response means the tested config improved over its parent;
negative means it deteriorated. Both paired cost and population deltas are
improvement-oriented: larger is better. supported_config is the measured winner,
opposed_config the loser; describe that orientation without reversing it.
Use exact evidence_refs and parameters in every cited row's hypothesis_parameters.
Choose a relevant subset of rows for each hypothesis, not all rows by default.
For multiple parameters, cite only references present in every parameter's list
in evidence_refs_by_parameter. Return no rule when evidence is insufficient.
Give inclusive observable context ranges. The program derives target values.
Input JSON: {input_json}
Return {{"rules":[{{"parameters":["parameter"],
"condition":{{"customer_count_min":0,"customer_count_max":1000,
"mean_capacity_fraction_min":0.0,"mean_capacity_fraction_max":1.0,
"stagnation_fraction_min":0.0,"stagnation_fraction_max":1.0,
"unique_position_ratio_min":0.0,"unique_position_ratio_max":1.0}},
"evidence_refs":["exact ref"],"rationale":"..."}}]}}"""


def repair_prompt(lane_contract, input_json):
    """Ask for explicit changes instead of regenerating a repeated configuration."""
    return f"""Correct the repeated rejected_config for the assigned lane.
{lane_contract}
Return only changed parameter keys. The program copies all other values from
rejected_config. Choose bounded values at the supplied digits precision.
The resulting full configuration must differ from current_config and all tested
configurations. If required_edits are supplied, change at least one of their
parameters relative to current_config while satisfying all required edits.
Input JSON: {input_json}
Return one JSON object with a changes map under the exact key "changes", containing actual parameter names and new values.
Use parameter names from configuration_space, not placeholder names. Each returned
value must actually differ from rejected_config at the supplied digits precision.
Do not include reason, expected_response, or a complete configuration."""


def lane_contract(role):
    """Describe the experiment's purpose without prescribing parameter values."""
    if role == "guided_improvement":
        return ("Extend productive target-side interactions or revise failed ones; "
                "use local responses and respect a selected rule's edits when supplied.")
    if role == "coverage_exploration":
        return "Explore a different region or joint mechanism independently of the incumbent and stored rules."
    if role == "mechanism_contrast":
        return ("Compare a different search mechanism while keeping unrelated controls "
                "at the reference. A single-control contrast is useful when it isolates "
                "the proposed mechanism; do not add changes just to increase edit count. "
                "A configuration tested at an earlier solver state may be retested here.")
    if role == "memory_validation":
        return "Test the selected rule's edits against current target-side evidence."
    raise ValueError(f"unknown RULER role: {role!r}")
