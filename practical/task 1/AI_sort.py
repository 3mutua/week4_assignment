from typing import List, Dict, Any

def sort_dicts_by_key(lst: List[Dict[str, Any]], key: str, reverse: bool = False, missing: str = 'last') -> List[Dict[str, Any]]:
    if missing not in ('last', 'first', 'raise'):
        raise ValueError("missing must be one of 'last', 'first', or 'raise'")

    present = [d for d in lst if key in d]
    missing_list = [d for d in lst if key not in d]

    if missing == 'raise' and missing_list:
        raise KeyError(f"Key {key!r} missing from some dictionaries")

    try:
        present_sorted = sorted(present, key=lambda d: d[key], reverse=reverse)
    except TypeError:
        present_sorted = sorted(present, key=lambda d: str(d[key]), reverse=reverse)

    return present_sorted + missing_list if missing == 'last' else missing_list + present_sorted