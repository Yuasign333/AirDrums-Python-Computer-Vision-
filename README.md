# AI Air Drums (work in progress)

Play a virtual drum kit with your webcam. This is my first personal project experimenting with AI and computer vision, so it is **unfinished** and still rough in places.

<img width="1902" height="1093" alt="image" src="https://github.com/user-attachments/assets/e3f6775b-9a80-48ac-ab39-1548698bf277" />

<img width="1578" height="1071" alt="image" src="https://github.com/user-attachments/assets/c972dbf2-933c-47c0-81a2-f7ea3854d78a" />

<img width="1917" height="948" alt="image" src="https://github.com/user-attachments/assets/9366df39-fde5-43e1-88b9-30e2394e4ba9" />




## Features

- Real-time hand tracking with 21 landmarks per hand (MediaPipe)
- Experimental drumstick detection (OpenCV and NumPy)
- Leg tracking to trigger the kick drum
- Neon wireframe, first-person style drum kit with hit animations
- Recorded drum samples, with soft and hard hits on the snare and toms
- Small camera preview showing what the computer sees

## Requirements

- Windows with a webcam (the camera code uses DirectShow)
- Python 3.9 to 3.12
- Internet on the first run, to download the drum samples

## Setup

```bash
pip install mediapipe==0.10.21 opencv-python numpy pygame
python air_drums.py
```

## How to play

1. Sit so your hands are clearly visible, with light in front of you.
2. Hold your hands in a relaxed position and press **C** to center.
3. Strike downward onto a drum, then lift to reset.
4. For the kick, lift a knee or foot and drop it (legs must be in frame), or press **Space**.

| Key | Action |
| --- | --- |
| C | Center hands |
| Space | Kick drum |
| F | Fullscreen |
| Q | Quit |

## Known issues

- Stick detection can latch onto other edges, such as furniture or clothing.
- A strike can trigger a neighboring drum, especially the hi-hat and snare.
- There is noticeable delay at low frame rates (around 20 FPS on my setup).
- Leg tracking is unreliable unless the knees are clearly visible.

## Roadmap

- [ ] Drum lock-in, so a strike only plays the drum being aimed at
- [ ] Wider spacing between drums
- [ ] Groove awareness, so a steady hi-hat and snare beat doesn't stray to the crash
- [ ] Smoother real-time stick movement that matches the real stick
- [ ] Separate rendering from tracking, for a smoother UI and less delay
- [ ] More reliable stick detection (colored tip or a trained model)
- [ ] Guided calibration screen for hand position and reach
- [ ] Open and closed hi-hat using the foot
- [ ] More velocity levels for natural dynamics
- [ ] More realistic drum visuals and hit effects
- [ ] Record and replay a beat

## Credits

- Hand and pose tracking: [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- Drum samples: [Sonic Pi](https://github.com/sonic-pi-net/sonic-pi) sample library (CC0)






## Sample Video:

[screen-capture (22).webm](https://github.com/user-attachments/assets/cc48b8d4-b80e-4364-8623-828a917d8e53)



