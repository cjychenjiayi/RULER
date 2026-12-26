"""Prompts for TSP-GA experiment planning."""

TSP_GA_SYSTEM_PROMPT = """You control one exhaustive-2opt TSP genetic algorithm.
Only four controls exist: crossover_rate, mutation_rate, immigrant_fraction,
and elite_fraction. Return one complete four-parameter configuration for
evidence-guided exploration. A useful global candidate tests a distinct
interaction suggested by the observed state and paired outcomes; it does not
maximize distance by placing every parameter on a bound. Use a boundary value
only when the supplied evidence supports that choice. Never repeat a reserved
configuration. Base your proposal only on the supplied search state and trial
evidence. Return one JSON object, never an array, and no prose outside JSON.
"""

TSP_GA_ROLE_SYSTEM_PROMPT = """Choose the role of one TSP configuration experiment.
Use exactly one of memory_validation, guided_improvement, mechanism_contrast, or
coverage_exploration. The role states why the solver lane is useful; it does not
impose parameter values. Use only supplied observable state and paired outcomes.
Use the supplied role-usage counts to avoid collapsing every global experiment
into one label. Prefer an unused role when it accurately describes the proposed
experiment; a novel global alternative is normally mechanism_contrast or
coverage_exploration rather than memory_validation.
Return one JSON object and no prose outside JSON.
"""

TSP_GA_MEMORY_SYSTEM_PROMPT = """Summarize measured TSP-GA experiments into
transferable hypotheses. Describe observable conditions, interacting parameter
changes, and expected responses. Cite the supplied supporting evidence; account
for supplied contradictions. Return compact JSON only."""

TSP_GA_MEMORY_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"hypotheses": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "rule_id": {"type": "string"},
                "evidence_refs": {"type": "array", "items": {"type": "string"}},
                "condition": {"type": "string"},
                "guidance": {"type": "string"},
                "expected_response": {"type": "string"},
            },
            "required": ["rule_id", "evidence_refs", "condition", "guidance", "expected_response"],
            "additionalProperties": False,
        },
    }},
    "required": ["hypotheses"],
    "additionalProperties": False,
}


def memory_prompt(input_json):
    """Ask for reusable lessons grounded in the completed experiments."""
    return f"""Summarize at most two hypotheses for the listed rule_ids.
Use each rule's supporting_evidence_refs; do not treat ties or parent gain as
support. Express when the observed configuration interaction is worth testing,
not that it will always improve. Keep condition and guidance under 20 words.
Condition describes the supplied search state; guidance describes the tested
parameter changes; expected_response describes the paired tour-length response.
Input JSON: {input_json}
Return {{"hypotheses":[{{"rule_id":"listed id","evidence_refs":["listed ref"],
"condition":"...","guidance":"...","expected_response":"..."}}]}}"""

def role_prompt(input_json):
    """Ask which experiment purpose the alternative trial should serve."""
    return f"""Choose the canonical RULER role for the global lane.

Input JSON:
{input_json}

Return:
{{"role":"memory_validation|guided_improvement|mechanism_contrast|coverage_exploration",
"reason":"observable experiment purpose"}}
"""

def configuration_prompt(input_json):
    """Ask for a complete configuration that serves the allocated experiment purpose."""
    return f"""Propose one complete TSP configuration for the global lane.
Execute the allocated_role supplied in the input; make the configuration
experiment serve that role using the supplied state and measured outcomes.
Use the observed search state and paired outcomes to test a coherent interaction
that is not covered by the stored package or local adjustment. Prefer an
interior interpolation or a targeted change over an all-boundary corner. Do not
repeat the current, reserved, or historically blocked configurations. A prior
configuration may be revisited only when it appears in
supported_revisit_configurations because its latest paired response was positive.

Input JSON:
{input_json}

Return one JSON object with fields "config" and "reason".
"config" must contain exactly crossover_rate, mutation_rate, immigrant_fraction,
and elite_fraction, each a finite JSON number within its supplied bounds.
Choose the numbers from the supplied state and measured outcomes.
"reason" must be a string explaining the observable search hypothesis.
"""


def configuration_retry_feedback(rejection_json):
    """Give the LLM feedback so a rejected proposal can be corrected."""
    return f"""\nThe previous configuration was rejected and was not evaluated.
Rejection JSON:
{rejection_json}
Correct every listed issue. Return a complete configuration within the supplied
bounds that differs from the current, reserved, and historically blocked
configurations. Do not repeat the rejected configuration or copy schema text.
Keep the allocated role and use only the supplied observable evidence.
"""
