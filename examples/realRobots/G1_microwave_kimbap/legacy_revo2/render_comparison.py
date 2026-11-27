"""Render full episodes with original cameras and aligned hand commands."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from revo2_candidate import convert_hand_command

SETTINGS = {
    'kimbap': ('microwave-kimbap_*', 1, ('front_view', 'left_wrist_view', 'right_wrist_view')),
    '0901': ('microwave-0901-*', 17, ('head_center', 'wrist_left', 'wrist_right')),
}
WIDTH, HEIGHT, HZ = 1312, 740, 50
DIVISOR = 2
FONT = Path('/usr/share/fonts/opentype/noto')
NAVY = (16, 27, 44)
PANEL = (24, 39, 59)
GRID = (49, 67, 87)
WHITE = (241, 247, 253)
DIM = (163, 185, 209)
TARGET = (99, 222, 228)
MEASURED = (255, 185, 115)
CAUTION = (255, 143, 116)
SIDES = ('left', 'right')


def text_font(size, bold=False):
    weight = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(str(FONT / f'NotoSansCJK-{weight}.ttc'), size, index=1)


def draw_time(value):
    return f'{int(value)//60:02d}:{value%60:05.2f}'


def matrix(column):
    column = column.combine_chunks()
    return column.values.to_numpy(zero_copy_only=False).reshape(len(column), -1)


def load_episode(dataset, ep, kind):
    source = dataset/'data/chunk-000'/f'episode_{ep:06d}.parquet'
    cols = ['observation.state', 'action', 'frame_index', 'timestamp']
    if kind == 'kimbap':
        for side in SIDES:
            cols.extend([f'g1.action.reference.hand.{side}.normalized_present',
                         f'g1.observation.hand.{side}.joints.valid', f'vr.operator.hand.{side}_trigger'])
    table = pq.read_table(source, columns=cols)
    state, action = (matrix(table[k]) for k in ('observation.state', 'action'))
    n = len(table)
    ticks = table['frame_index'].to_numpy()
    np.testing.assert_array_equal(ticks, np.arange(n))
    np.testing.assert_allclose(table['timestamp'].to_numpy(), ticks/HZ, atol=1e-6)
    hands = []
    for h, side in enumerate(SIDES):
        if kind == 'kimbap':
            start_a, start_s = [(101, 2), (125, 28)][h]
            command = action[:, start_a:start_a+6]
            valid = table[f'g1.action.reference.hand.{side}.normalized_present'].to_numpy()
            observed = np.where(
                table[f'g1.observation.hand.{side}.joints.valid'].to_numpy()[:, None],
                state[:, start_s:start_s+6], np.nan,
            )
            info = {'grip': table[f'vr.operator.hand.{side}_trigger'].to_numpy()}
        else:
            start_a, start_s = [(9, 24), (35, 69)][h]
            legacy = action[:, start_a:start_a+7]
            command, valid = convert_hand_command(legacy)
            observed = state[:, start_s:start_s+6]
            np.testing.assert_allclose(state[:, start_s-1], observed.mean(axis=1), atol=1e-12)
            info = {'grip': legacy[:, 0], 'mode': legacy[:, 1].astype(np.int32), 'legacy': legacy}
        hands.append(dict(command=np.where(valid[:, None], command, np.nan), observed=observed, valid=valid, **info))
    return n, hands


def make_template(kind, ep, n):
    im = Image.new('RGB', (WIDTH, HEIGHT), NAVY)
    draw = ImageDraw.Draw(im)
    title = 'Kimbap · 기록된 Revo2 명령' if kind == 'kimbap' else '0901 · Revo2 6축 변환 후보'
    draw.text((24, 12), title, font=text_font(27, True), fill=WHITE)
    draw.text((25, 51), f'train {ep:03d} · {n/HZ:.2f}초 · 실영상과 센서 기록 동기화',
              font=text_font(14), fill=DIM)
    draw.text((24, 79), '정면' if kind == 'kimbap' else '정면 · 좌안', font=text_font(14, True), fill=DIM)
    draw.text((24, 471), '왼손목', font=text_font(14, True), fill=DIM)
    draw.text((350, 471), '오른손목', font=text_font(14, True), fill=DIM)
    legend = '기록 명령' if kind == 'kimbap' else '변환 후보 명령'
    draw.line((705, 59, 729, 59), fill=TARGET, width=3)
    draw.text((738, 47), legend, font=text_font(14), fill=WHITE)
    draw.line((878, 59, 902, 59), fill=MEASURED, width=3)
    draw.text((911, 47), '실측 관절값', font=text_font(14), fill=WHITE)
    for side, top in enumerate((96, 412)):
        draw.rounded_rectangle((691,top,1288,top+300), radius=13, fill=PANEL)
        draw.text((707,top+7), ('왼손', '오른손')[side], font=text_font(19, True), fill=WHITE)
        draw.text((1108, top+28), '명령', font=text_font(12), fill=TARGET)
        draw.text((1200, top+28), '실측', font=text_font(12), fill=MEASURED)
        for axis in range(6):
            y = top+48+37*axis
            draw.text((706, y+4), f'축 {axis+1}', font=text_font(13), fill=DIM)
            for xx in (756,822,888,954,1020,1086):
                draw.line((xx,y,xx,y+29), fill=GRID)
            draw.line((756,y+29,1086,y+29),fill=GRID)
        draw.text((756,top+271), '−5초', font=text_font(12), fill=DIM)
        draw.text((1088,top+271), '현재', font=text_font(12), fill=DIM, anchor='ra')
    return np.array(im)


def video_capture(path, n):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps != HZ or frames != n:
        raise RuntimeError(f'Video/data mismatch for {path}: {fps} Hz / {frames} frames, expected {HZ} / {n}')
    return cap


def image_tile(canvas, frame, box, stereo=False):
    x, y, w, h = box
    if stereo:
        frame = frame[:, :frame.shape[1]//2]
    factor = min(w/frame.shape[1], h/frame.shape[0])
    fw, fh = (round(frame.shape[1]*factor), round(frame.shape[0]*factor))
    sx, sy = x+(w-fw)//2, y+(h-fh)//2
    resized = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    canvas[sy:sy+fh,sx:sx+fw] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def draw_series(canvas, x, y, values, color):
    finite = np.isfinite(values)
    if not finite.any():
        return
    points = np.column_stack([x, y+np.rint((1.0-np.clip(values, 0, 1))*29)])
    if finite.all():
        cv2.polylines(canvas, [points.astype(np.int32)], False, color, 2, cv2.LINE_AA)
        return
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False]))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop-start > 1:
            cv2.polylines(canvas, [points[start:stop].astype(np.int32)], False, color, 2, cv2.LINE_AA)
        else:
            cv2.circle(canvas, tuple(points[start].astype(int)), 1, color, -1, cv2.LINE_AA)


def draw_panel(canvas, tick, hand, top, kind):
    window = np.arange(max(0, tick-5*HZ), tick+1, 2)
    x = np.rint(1086+(window-tick)*330/(5*HZ))
    for axis in range(6):
        y = top+48+37*axis
        for key, color, tx in [('observed', MEASURED, 1200), ('command', TARGET, 1108)]:
            values = hand[key]
            draw_series(canvas, x, y, values[window, axis], color)
            now = values[tick, axis]
            label = f'{now:.2f}' if np.isfinite(now) else '--'
            cv2.putText(canvas, label, (tx,y+19), cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1, cv2.LINE_AA)
    if kind == '0901':
        mode = hand['mode'][tick]
        status = f'mode {mode} / grip {hand["grip"][tick]:.2f}'
    else:
        status = f'VR trigger {hand["grip"][tick]:.2f}'
    if not hand['valid'][tick]:
        status += ' / unavailable'
    cv2.putText(canvas, status, (812,top+26), cv2.FONT_HERSHEY_SIMPLEX, .48,
                DIM if hand['valid'][tick] else CAUTION, 1, cv2.LINE_AA)


def render(kind, data_root, output):
    pattern, episode, views = SETTINGS[kind]
    dataset = next(data_root.glob(pattern))/'train'
    output.mkdir(parents=True, exist_ok=True)
    n, hands = load_episode(dataset, episode, kind)
    template = make_template(kind, episode, n)
    video_root = dataset/'videos/chunk-000'
    cameras = [video_capture(video_root/f'observation.images.{view}'/f'episode_{episode:06d}.mp4', n)
               for view in views]
    boxes = [(24,101,640,358),(24,495,314,217),(350,495,314,217)]
    filename = output / f'{kind}_hand_commands.mp4'
    partial = filename.with_suffix('.partial.mp4')
    command = [
        'ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
        '-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(HZ//DIVISOR),'-i','pipe:0','-an',
        '-c:v','libx264','-threads','4','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(partial),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for tick in range(0,n,DIVISOR):
                frame = template.copy()
                for i,(cap,box) in enumerate(zip(cameras,boxes)):
                    if tick > 0 and not cap.grab():
                        raise RuntimeError(f'Could not skip video frame {tick-1}')
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError(f'Could not read video frame {tick}')
                    image_tile(frame, image, box, stereo=kind=='0901' and i==0)
                cv2.putText(frame, f'{draw_time(tick/HZ)} / {draw_time(n/HZ)}', (1072, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, WHITE, 1, cv2.LINE_AA)
                for top, hand in zip((96, 412), hands):
                    draw_panel(frame, tick, hand, top, kind)
                cv2.line(frame,(24,727),(1288,727),GRID,2)
                cv2.line(frame,(24,727),(24+round(1264*(tick+1)/n),727),TARGET,2)
                encoder.stdin.write(frame.tobytes())
                if tick % 1500 == 0:
                    print(kind, tick, '/', n, flush=True)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError('FFmpeg encoding failed')
    finally:
        for camera in cameras:
            camera.release()
    partial.replace(filename)
    arrays = {'frame_index': np.arange(n), 'timestamp': np.arange(n)/HZ}
    meta = {'episode_index':episode,'frames':n,'duration_s':n/HZ}
    for side,hand in zip(SIDES,hands):
        arrays.update({f'{side}_{k}': v for k,v in hand.items()})
        meta[side] = {'valid_command_frames':int(hand['valid'].sum())}
        if 'mode' in hand:
            meta[side]['mode_counts'] = np.bincount(hand['mode'],minlength=4).tolist()
    np.savez_compressed(output/f'{kind}_hand_commands.npz',**arrays)
    (output/f'{kind}_hand_commands.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(filename,json.dumps(meta),flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SETTINGS)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.kind, args.data_root, args.output)
