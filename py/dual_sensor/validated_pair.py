"""Shared two-photo entry point for declared single-gas conditions."""
from pathlib import Path

from .h2_balanced_reader import load_model, file_hash
from .h2_only_reader import H2OnlyReader
from .rh_color_reader import ColorHumidityReader

H2_MODEL = Path(__file__).parent / 'models/h2_balanced_v1/model.json'


def read_pair(initial, reaction, *, condition, rectangles=None):
    """Keep experimental condition separate from the photo prediction.

    Rectangles are normalized x0,y0,x1,y1 coordinates on the initial photo.
    H2 requires a flame rectangle; RH requires flame and drop rectangles.
    """
    if condition not in ('h2_only', 'rh_only', 'simultaneous'):
        raise ValueError('condition must be h2_only, rh_only or simultaneous')
    if initial is None or reaction is None:
        raise ValueError('both photographs must be readable')
    if rectangles is not None:
        required = ('flame',) if condition == 'h2_only' else ('flame', 'drop')
        for name in required:
            box = rectangles.get(name, [])
            if len(box) != 4 or not all(0 <= float(v) <= 1 for v in box):
                raise ValueError(f'invalid normalized {name} rectangle')
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError(f'empty {name} rectangle')
    try:
        if condition == 'h2_only':
            if rectangles is None:
                from .auto_regions import auto_rectangles
                rectangles = auto_rectangles(initial)['rectangles']
            import json
            freeze = json.loads(H2_MODEL.with_name('freeze.json').read_text(encoding='utf-8'))
            if file_hash(H2_MODEL) != freeze['model_sha256']:
                raise ValueError('frozen H2 model checksum mismatch')
            model = load_model(H2_MODEL)
            answer = H2OnlyReader(initial, rectangles).read(reaction, model)
            answer['model_sha256'] = file_hash(H2_MODEL)
        elif condition == 'simultaneous':
            from .simultaneous_reader import read_simultaneous
            answer = read_simultaneous(initial, reaction, rectangles)
        else:
            reader = ColorHumidityReader(initial, rectangles=rectangles)
            answer = reader.read(reaction, verified_rh_only=True)
            # The reader's experimental flag is provenance, not a refusal.
            # Both browser UIs expect status=ok for a usable numeric reading.
            native_status = answer.get('status')
            answer['reader_status'] = native_status
            usable = (answer.get('value') is not None and answer.get('band') is not None
                      and native_status in (None, 'ok', 'experimental_rh_only'))
            answer['status'] = 'ok' if usable else native_status or 'rejected'
            answer['model'] = reader.provenance()
            answer['model_sha256'] = file_hash(reader.model_path)
        answer['condition'] = condition
        return answer
    except (LookupError, ValueError) as error:
        return dict(status='rejected', reason=str(error), condition=condition)
