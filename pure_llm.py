"""Direct LLM-written pipeline based on the original hmm_fast helpers."""
import time
import cv2
import numpy as np
import original_fast as h
import collect_windows as c
import object_detector as obj
from session import Session


class PureLLM(Session):
    def __init__(self, args):
        super().__init__(args, h)

    def calibrate(self):
        points = self.selector.completed_corners
        manual = points is not None
        if not manual and self.projection is None and not self.selector.pending and self.i % 5 == 0:
            points, self.edges = h.get_projection_corners(self.frame)
        if points is not None and self.t.calibrate(points, self.depth, self.intr, self.world):
            self.projection = h.order_points(points)
            if manual:
                self.selector.mark_calibrated()

    def objects(self):
        a = self.a
        if self.detector is None or self.i % a.object_interval:
            return
        self.object_calls += 1
        self.result = self.detector.infer(self.frame)
        self.obj_state = h.build_object_api_state(self.result, self.i, self.now,
            self.depth, self.intr, self.world, self.t)
        lines = obj.format_object_detection_lines(self.result)
        if lines and self.now - self.obj_at >= a.object_output_interval:
            print(*lines, sep='\n', flush=True)
            self.obj_at = self.now

    def track(self, result):
        a = self.a
        hands = h.extract_hand_candidates(result, a.max_hands, a.swap_handedness)
        h.attach_tracking_measurements(hands, self.width, self.height,
                                       self.depth, self.intr, self.world)
        update = self.tracker.update(hands, self.now)
        for tid in update.created_track_ids:
            self.runtimes[tid] = h.HandRuntime(tid, a.window_size, a.smooth,
                a.touch_distance, a.touch_release_distance, a.touch_debounce_frames)
        self.people.update(self.tracker.tracks, update.created_track_ids,
                           update.removed_tracks, self.now)
        for old in update.removed_tracks:
            self.runtimes.pop(old.track_id, None)
        self.assign = update.assignments

    def classify(self, r, landmarks):
        a = self.a
        row = c.extract_features(self.i, self.now, landmarks, r.previous, self.depth,
            self.width, self.height, feature_width=c.CAMERA_WIDTH, feature_height=c.CAMERA_HEIGHT)
        r.previous = row
        r.features.append(row)
        r.frames_since_prediction += 1
        if len(r.features) < a.window_size or r.frames_since_prediction < a.step_size:
            return False
        r.frames_since_prediction = 0
        x = np.asarray([[f[k] for k in self.model['feature_columns']] for f in r.features],
                       dtype=np.float64)
        self.hmm_calls += 1
        r.last_result = h.predict_window(self.model, x, apply_rejection=not a.no_rejection)
        r.votes.append(r.last_result['label'])
        r.stable_label = h.output_label(h.stable_vote(r.votes))
        return True

    def interact(self, tid):
        r = self.runtimes[tid]
        track = self.tracker.tracks[tid]
        name = h.track_display_name(track)
        cand = self.assign.get(tid)
        obs = {}
        if cand is not None:
            r.mark_seen(cand, track)
            r.palm_world = cand['tracking_world']
            r.palm_pixel = cand['tracking_pixel']
            r.palm_screen, _ = self.t.transform(r.palm_pixel, r.palm_world)
            r.palm_plane_distance = self.t.distance_to_plane(r.palm_world)
            obs = h.build_fingertip_observations(cand['landmarks'], self.width, self.height,
                                                self.depth, self.intr, self.world, self.t)
            index = obs.get('Index', {})
            r.index_world = index.get('world')
            r.index_screen = index.get('screen')
            r.index_plane_distance = index.get('distance')
        contacts, changes = r.touch_tracker.update(obs)
        r.active_contacts, r.touch_transitions = contacts, changes
        if changes or (cand is not None and contacts and
                       self.now - r.last_touch_output_time >= self.a.touch_output_interval):
            print(h.format_touch_output(name, contacts, changes), flush=True)
            r.last_touch_output_time = self.now
        predicted = False
        if cand is None:
            if not contacts and r.interaction_label == 'Touch':
                r.interaction_label = r.stable_label
            r.mark_missing(self.a.hand_lost_frames)
        else:
            predicted = self.classify(r, cand['landmarks'])
            r.interaction_label = h.resolve_interaction_label(r.stable_label, cand['landmarks'],
                bool(contacts), self.a.cover_min_angle, self.a.cover_gap_ratio)
            if predicted and not contacts and not changes:
                state = r.interaction_label in h.API_STATE_LABELS
                if state or self.now - r.last_emit_time >= self.a.cooldown:
                    print(h.format_action_output(r.interaction_label, r.index_world, name), flush=True)
                    if not state:
                        r.last_emit_time = self.now
        return r, name, cand, obs, changes, predicted

    def present(self):
        if not self.assign and not any(r.active_contacts or tr for r,_,_,_,tr,_ in self.outputs):
            if self.now - self.idle_at >= .5:
                print(h.format_action_output('Idle', None), flush=True)
                self.idle_at = self.now
        self.i += 1
        now = time.monotonic()
        if now - self.fps_at >= 1:
            self.fps = (self.i-self.fps_i)/(now-self.fps_at)
            self.fps_at, self.fps_i = now, self.i
        if 0 < self.a.fps_output_interval <= now-self.log_at:
            print(f'FPS: {(self.i-self.log_i)/(now-self.log_at):.1f}', flush=True)
            self.log_at, self.log_i = now, self.i
        if self.R['preview'] or self.recorder is not None:
            self.draw(self.R['preview'])
            if self.recorder is not None:
                self.recorder.write(self.canvas)
            if self.R['preview']:
                cv2.imshow('hmm_live', self.canvas)
                if self.a.show_edges and self.edges is not None:
                    cv2.imshow('projection_edges', self.edges)
        self.handle_keys()
        if self.key == ord('q'):
            self.R['run'] = False

    def cycle(self):
        aligned = self.align.process(self.capture())
        self.color, self.depth = aligned.get_color_frame(), aligned.get_depth_frame()
        if not self.color or not self.depth:
            return
        if self.filters:
            self.depth = c.process_depth_frame(self.depth, self.filters)
        self.frame = np.asanyarray(self.color.get_data())
        self.height, self.width = self.frame.shape[:2]
        self.now = time.time()
        self.calibrate()
        result = h.infer_hands(self.backend, self.frame)
        self.objects()
        self.track(result)
        self.outputs = [self.interact(tid) for tid in sorted(self.tracker.tracks)]
        self.present()


if __name__ == '__main__':
    from measure import launch
    launch('llm', PureLLM)

