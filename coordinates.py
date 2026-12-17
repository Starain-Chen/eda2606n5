"""Explicit image-to-evaluation conversion; no content-based guessing."""
import copy


def to_bottom_left(result, height):
    result = copy.deepcopy(result)
    for component in result['components'].values():
        x1, y1, x2, y2 = component['bbox']
        component['bbox'] = [x1, height-y2, x2, height-y1]
    for pins in result['pins'].values():
        for pin in pins.values():
            pin['point']['y'] = height-pin['point']['y']
    for net in result['nets'].values():
        for edge in net['edges'].values():
            for point in edge:
                point['y'] = height-point['y']
    return result
