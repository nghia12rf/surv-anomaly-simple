import numpy as np

class CentroidTracker:
    def __init__(self, max_dist=40, max_age=10, hist_len=10):
        self.max_dist = max_dist
        self.max_age = max_age
        self.hist_len = hist_len
        self.next_id = 0
        self.tracks = {}  # tid -> dict

    def _centroid(self, box):
        x,y,w,h = box
        return (x + w/2.0, y + h/2.0)

    def _speed(self, hist):
        if len(hist) < 2: return 0.0
        (x1,y1),(x2,y2) = hist[-2], hist[-1]
        return float(np.hypot(x2-x1, y2-y1))

    def update(self, boxes):
        # age all tracks
        for t in self.tracks.values():
            t['age'] += 1

        # assign greedily
        used = set()
        for tid, t in list(self.tracks.items()):
            if not boxes: continue
            cx, cy = t['centroid']
            d = [np.hypot(cx - self._centroid(b)[0], cy - self._centroid(b)[1]) for b in boxes]
            j = int(np.argmin(d))
            if d[j] <= self.max_dist and j not in used:
                used.add(j)
                box = boxes[j]
                t['bbox'] = box
                t['centroid'] = self._centroid(box)
                t['hist'].append(t['centroid'])
                t['hist'] = t['hist'][-self.hist_len:]
                t['speed'] = self._speed(t['hist'])
                t['age'] = 0

        # add new tracks for unassigned boxes
        for j, b in enumerate(boxes):
            if j in used: continue
            c = self._centroid(b)
            self.tracks[self.next_id] = {
                'bbox': b,
                'centroid': c,
                'hist': [c],
                'speed': 0.0,
                'age': 0
            }
            self.next_id += 1

        # remove stale
        stale = [tid for tid,t in self.tracks.items() if t['age'] > self.max_age]
        for tid in stale:
            del self.tracks[tid]

        return self.tracks
