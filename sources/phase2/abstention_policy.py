"""Políticas de abstención para los prompts de Fase 2.

El prompt primario incluye una única frase que autoriza la abstención:

    - If the evidence is insufficient, set decision to "abstain".

Esta frase se sustituye por una política distinta sin tocar el resto del
prompt. Las políticas viven aquí, en una función pura, para que el contrato se
pueda probar sin llamar al LLM y para que cualquier experimento que las use
registre exactamente el mismo texto.

Políticas:

``base``
    La frase primaria. Es la que sostiene el corpus publicado.

``meta``
    Permite abstenerse, pero como juicio del propio modelo: solo si no puede
    defender ninguna etiqueta. Aclara que los valores ausentes no son, por sí
    solos, motivo de abstención y que una etiqueta con confianza baja sigue
    siendo una decisión. Es una variante exploratoria, no el prompt primario.

``no_abstain``
    Fuerza una decisión. Sirve como cota superior de cobertura y como control
    de la política de respuesta.
"""
from __future__ import annotations

BASE_ABSTENTION_RULE = (
    '- If the evidence is insufficient, set decision to "abstain".'
)

META_ABSTENTION_RULE = (
    "- You may set decision to \"abstain\" only if, in your judgment, no label "
    "can be defended from the available features. Missing values are not by "
    "themselves a reason to abstain: use the features that are present and "
    "weigh the remaining evidence. A low-confidence label is still a decision; "
    "report it with lower confidence instead of abstaining."
)

NO_ABSTAIN_RULE = "Always provide a decision. Do not abstain."

POLICY_BASE = "base"
POLICY_META = "meta"
POLICY_NO_ABSTAIN = "no_abstain"

ALL_POLICIES = (POLICY_BASE, POLICY_META, POLICY_NO_ABSTAIN)

_REPLACEMENTS = {
    POLICY_META: META_ABSTENTION_RULE,
    POLICY_NO_ABSTAIN: NO_ABSTAIN_RULE,
}


def apply_abstention_policy(prompt: str, policy: str) -> str:
    """Aplica una política de abstención a un prompt ya construido.

    Args:
        prompt: prompt completo que contiene la frase primaria de abstención.
        policy: ``base``, ``meta`` o ``no_abstain``.

    Returns:
        El prompt con la frase sustituida. Con ``base`` se devuelve intacto.

    Raises:
        ValueError: si la política no existe o si el prompt no contiene la
            frase primaria (señal de que se está aplicando al prompt equivocado).
    """
    if policy == POLICY_BASE:
        return prompt
    try:
        replacement = _REPLACEMENTS[policy]
    except KeyError as exc:
        raise ValueError(
            f"política de abstención no válida: {policy!r}; "
            f"valores permitidos: {ALL_POLICIES}"
        ) from exc

    if BASE_ABSTENTION_RULE not in prompt:
        raise ValueError(
            "el prompt no contiene la frase primaria de abstención; "
            "no se puede aplicar la política"
        )

    return prompt.replace(BASE_ABSTENTION_RULE, replacement, 1)
