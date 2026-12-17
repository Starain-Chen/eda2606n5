"""Align predicted component text with the 2026-11-06 open-GT conventions.

Observed conventions in open_GT1106 (13 public cases, 350 components):
  r / c / l        Name == designator, value == exact printed parameter
  gnd / v          Name == designator, value == exact printed rail text
  pin              Name == designator, value == None
  net_input/output Name == printed net label, value == None
  led / d / switch Name == printed part model, or None when none is printed
  box              Name == printed chip/connector model, or None when none

Two deterministic repairs follow from that:
  1. a net-label port must not repeat its label in value;
  2. a non-box symbol whose Name is only its designator has no model text, so
     Name becomes None -- unless the model text was captured in value, in which
     case it is promoted to Name (the 1029-era switch convention).

No coordinate, pin, net, key or hyperGraph reference is touched.
"""

PORTS = {'net_input', 'net_output', 'net_short', 'net_bidirection'}
TEXT_FROM_VALUE = {'switch', 'led', 'd', 'box'}


def _identifier(cid):
    return isinstance(cid, str) and cid == cid.strip() and cid


def normalize_semantics(result):
    """Return (result, changes). Idempotent."""
    changes = []
    components = result.get('components') or {}
    for cid, component in components.items():
        if not isinstance(component, dict) or not _identifier(cid):
            continue
        kind = component.get('type')
        name = component.get('Name')
        value = component.get('value')

        if kind in PORTS:
            if value is not None:
                changes.append({'component': cid, 'action': 'port value -> null',
                                'before': value})
                component['value'] = None
            continue

        if kind in TEXT_FROM_VALUE:
            promoted = None
            if isinstance(value, str) and value.strip() and value.strip() != cid:
                promoted = value.strip()
            designator_only = name in (None, '', cid)
            if designator_only and promoted:
                changes.append({'component': cid, 'action': 'name <- value',
                                'before': name, 'after': promoted})
                component['Name'] = promoted
            elif designator_only and name is not None:
                changes.append({'component': cid, 'action': 'designator name -> null',
                                'before': name})
                component['Name'] = None
            if value is not None:
                changes.append({'component': cid, 'action': 'value -> null',
                                'before': value})
                component['value'] = None
            continue

        if kind == 'pin' and value is not None:
            changes.append({'component': cid, 'action': 'pin value -> null',
                            'before': value})
            component['value'] = None
    return result, changes
