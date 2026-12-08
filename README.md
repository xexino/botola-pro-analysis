# Botola Pro Analysis

Computer-vision analysis of **Botola Pro** (Moroccan first division) matches from public broadcast
footage (YouTube): player/ball/referee tracking, team assignment by shirt colour, projection onto a
2D pitch, possession, speed and distance — then a per-match report.

Built on [mradovic38/football-analysis](https://github.com/mradovic38/football-analysis) (MIT,
imported at commit `1aaac24`). See [LICENSE](LICENSE).

## Quick start on a free GPU (Kaggle)

Open [`notebooks/botola_pro_gpu.ipynb`](notebooks/botola_pro_gpu.ipynb) on **Kaggle** (free GPU, ~30 h/week,
runs up to 12 h with the browser closed). It trains the models on the first run, gets the match video,
finds the shirt colours, runs the analysis and shows the report. Setup steps are at the top of the notebook.
It also runs on Google Colab.

## Workflow for one match

```bash
pip install -r requirements.txt          # torch line needs the CUDA wheel index, see below

# 1. Get the footage (official league/club uploads or footage you have rights to use)
python scripts/download_match.py "<youtube-url>" --name 2026-27_md05_RCA_WAC
#    or a section only:  --section 00:02:30-00:48:00

# 2. Create the match config
cp configs/matches/example.yaml configs/matches/2026-27_md05_RCA_WAC.yaml
#    edit teams, video.path, start_seconds, pitch size

# 3. Calibrate shirt colours as they look on this broadcast
python scripts/suggest_jersey_colors.py --video data/videos/2026-27_md05_RCA_WAC.mp4 --start 300
#    paste the RGB values into the YAML; check data/outputs/_jersey_samples/*.jpg for home vs away

# 4. Run the analysis (headless on a GPU server / Colab: --no-preview; full 90 min: --no-video)
python run_match.py configs/matches/2026-27_md05_RCA_WAC.yaml --no-preview

# 5. Read data/outputs/<match.id>/report.md  (rebuild any time: python scripts/match_report.py data/outputs/<match.id>)
```

Outputs per match (`data/outputs/<match.id>/`, git-ignored):

| File | Content |
|---|---|
| `object_tracks.jsonl` | one line per frame: players, goalkeepers, referees, ball — bbox, club, pitch projection, speed, ball possession |
| `keypoint_tracks.jsonl` | detected pitch keypoints per frame |
| `report.md`, `team_summary.json` | possession %, possession time, visible distance, top speed, time per third |
| `track_stats.csv` | per track: club, visible time, distance, max/avg speed, time on the ball |
| `annotated.mp4` | annotated broadcast + 2D pitch view |

### Models

The detection weights are not in the repo. Train them with the notebooks in
[`models/train`](models/train) (they pull datasets from Roboflow; put `ROBOFLOW_API_KEY = "..."` in
a git-ignored `config.py`) and save them as:

- `models/weights/object-detection.pt` — ball / goalkeeper / player / referee (YOLO11)
- `models/weights/keypoints-detection.pt` — 32 pitch keypoints (YOLO pose)

The public datasets are European broadcasts. **Fine-tuning on a few hundred labelled Botola Pro
frames** (different camera heights, stadium lighting, artificial pitches, kits) is the first big
accuracy win — see roadmap.

`torch==2.4.1+cu118` needs: `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118`
(or install the torch build matching your GPU / CPU first and remove that line).

## Known limits (read before trusting numbers)

- **Track IDs are not players.** ByteTrack IDs restart after camera cuts, replays and close-ups,
  so stats are per track segment. Linking tracks to named players (shirt numbers, line-ups) is on
  the roadmap.
- **Only what the camera shows is measured.** Distances are "visible distance", not total running.
- **Thirds are left/middle/right of the TV picture**; teams change ends at half-time.
- Shirt-colour team assignment breaks when kits are similar (e.g. two red kits) — calibrate per match,
  and check the annotated video.
- Replays and studio segments are not filtered yet; use `start_seconds` / `--section` to cut them.

## Changes from upstream

- `botola/` package: match YAML configs, pipeline builder, post-match report.
- `run_match.py`, `scripts/download_match.py`, `scripts/suggest_jersey_colors.py`, `scripts/match_report.py`.
- Tracks saved as JSON Lines (upstream rewrote one JSON array every frame — quadratic on a full match).
- Pitch size configurable (default 105 × 68 m; upstream assumed 100 × 50 m for speed).
- Headless mode (`show_preview=False`), no frame dump when no output video, no forced `os._exit`
  inside `process_video` when called from code, no unbounded per-frame track history in memory.
- Detections are rescaled from the actual frame size instead of an assumed 1920 × 1080.

## Roadmap

1. **Botola Pro fine-tuning set**: label frames from ~10 matches / different stadiums; retrain both models.
2. **Replay & close-up filter**: skip non-tactical shots (scene-cut + pitch-keypoint coverage).
3. **Player identity**: shirt-number OCR + line-up from the match sheet → per-player stats.
4. **Events**: passes, shots, turnovers from ball possession changes; pressing intensity; team shape
   (block height, width, line distances) per half.
5. **Season database**: store every match's outputs; compare teams and players across the Botola Pro season.

## Pipeline details (from upstream)

### [Comprehensive Object Detection and Tracking](tracking/object_tracker.py)
Detect and track players, goalkeepers, referees, and footballs using advanced computer vision techniques.

![image](https://github.com/user-attachments/assets/3d85e410-65af-4fb6-8c44-fdca717daf13)

#### Detection: 
The system processes multiple frames from a video feed, resizing them to 1280x1280 pixels for optimal performance. The **YOLO11s detection** model performs batch inference, identifying objects such as players, goalkeepers, referees, and the ball, returning bounding boxes and associated confidence scores.
#### Tracking:
Using the **Byte Tracker**, detected objects are tracked across frames. The tracking maintains the identities of objects as they move through the scene.


### [Field Keypoint Detection](tracking/keypoints_tracker.py)
Identify keypoints on the football field to facilitate accurate spatial analysis and improve the quality of data collected.

![image](https://github.com/user-attachments/assets/f14b0ac1-53e5-4a61-9880-0251e95135bd)

The KeypointsTracker utilizes the **YOLO11n pose** model to detect keypoints in video frames. Each frame undergoes contrast adjustment using histogram equalization to improve the visibility of keypoints, which enhances the model's detection capabilities. After preprocessing, frames are resized to 1280x1280 pixels to ensure compatibility with the model.

### [Player Club Assignment](club_assignment/club_assigner.py)
Automatically assign clubs to players based on jersey colors, streamlining the analysis process.

![372900133-d7c4e411-203c-4a56-8870-85bb072bee58](https://github.com/user-attachments/assets/051e004d-4a0c-405c-98a4-a609fa7570d6)

#### Color Masking: 
Applies a mask to images based on green color detection in the HSV color space. This masking helps to isolate players from the background by filtering out green areas (such as the field) and focusing on player jerseys. If the green coverage exceeds a specified threshold, the image is masked accordingly to improve jersey color detection.

#### Color Clustering: 
The dominant jersey color is identified through **K-Means clustering**. The jersey color is then extracted based on cluster analysis, distinguishing between player and background colors.

#### Club Prediction: 
Predicting which club a player belongs to based on the extracted jersey color. Calculating the closest color centroid associated with each club and assigning the player to the club with the nearest match. This functionality extends to both players and goalkeepers, differentiating between their respective color schemes.

### [Real-World Position Mapping](position_mappers)
Map real-world object positions to a 2D surface to enhance the understanding of gameplay dynamics.\
Real-world position mapping involves transforming detected object positions from a perspective view into a top-down representation. This process begins by identifying keypoints within the original perspective, which serve as reference points for the transformation. By computing a **homography matrix** based on these keypoints, the system establishes a relationship between the original perspective and the desired top-down view.
Once the homography matrix is obtained, the positions of detected objects, such as players or other entities, are projected into this new perspective. The result is a set of coordinates that accurately reflect the positions of these objects in the top-down view, facilitating analysis and visualization of their movements on the field. This mapping process is crucial for applications in sports analysis, enabling a clearer understanding of player positioning and strategies during a game.

### [Dynamic Voronoi Diagram](annotation/projection_annotator.py)
The Voronoi diagram represents regions of influence around a set of points, with each region containing all locations closest to one particular point compared to any other. In this context, each point represents a player's position on the field, and the resulting Voronoi regions give a visual indication of each player's area of control.

![image](https://github.com/user-attachments/assets/e10a0e76-4517-4656-8296-85a883bac940)

### [Ball Possession Calculation](ball_to_player_asignment)
Calculate ball possession effectively and assign possession to players, providing valuable insights into gameplay strategies.

![image](https://github.com/user-attachments/assets/43cb45ad-4f3c-4571-ac76-1d96304d0b88)

#### Nearest Player:
Ball possession is tracked by determining which player or team controls the ball at any given time. This is done by calculating the distance between the ball and players, and assigning possession to the nearest player if they are within a reasonable range. Once a player is identified as possessing the ball, their team is given credit for possession.

#### Determining ball validity:
To ensure the ball is valid, its movement is checked for consistency with the previous frames. If the ball moves too quickly or erratically (exceeding a defined speed threshold), it is considered invalid, and its position is disregarded. Since the penalty dot gets mistaken for a ball often, these positions are being invalidated.

#### Grace Periods:
The tracking system also includes a grace period, allowing a player or team to retain possession for a short time even if the ball briefly leaves their control. If no valid possession is detected for a while, possession is lost, and the system resets. There is also a ball grace period, which allows the system to briefly retain the last known possession if the ball temporarily disappears or its position becomes uncertain. This ensures possession isn't lost immediately when the ball goes out of view or experiences brief tracking issues.

#### Calculating Possession
Over time, these possession instances are accumulated to calculate the overall possession percentages for each team. These percentages give an indication of how much time each team has controlled the ball during the game.

### [Speed Estimation](speed_estimation/speed_estimator.py)
The speed estimation process in this context aims to calculate how fast players are moving on the football field using video footage.

![image](https://github.com/user-attachments/assets/b62e2fa1-a0d2-4164-9c8a-a25c176afdc4)

#### Real-World Scaling:
The football field in the video is measured in pixels, but real-world distances are needed to estimate speed. By knowing the actual dimensions of the field (in meters) and the dimensions in pixels, a scaling factor is created for both the x-axis and y-axis. This allows conversion from pixel distances to real-world meters.

#### Speed Calculation:
The Euclidean distance between the player’s current position and their previous position is calculated. This gives the distance the player has moved between frames, in meters.

The time difference between the two frames is computed based on the frame rate (frames per second, or FPS) of the video. This provides the duration over which the player moved the calculated distance.\
Speed is computed by dividing the distance traveled by the time difference. The result is in meters per second, which is then converted to kilometers per hour (km/h) by multiplying by 3.6.
A maximum speed limit is applied (e.g. 40 km/h) to ensure that the calculated speeds remain realistic.

#### Smoothing:
To reduce fluctuations in speed due to sudden changes or noise in the tracking data, a smoothing mechanism is applied. This uses a moving average over a defined number of frames (smoothing window). The speeds from previous frames are averaged with the current speed, giving a more stable speed estimate.

### Live Video Preview
Monitor the video processing in real-time with a live video preview, enhancing user interaction and analysis.

### [Tracking Data Storage](file_writing/tracks_json_writer.py)
Save tracking information to JSON files for further analysis and record-keeping, ensuring a comprehensive review of gameplay data.
## License

This project is licensed under the [MIT License](LICENSE). However, it uses the YOLO11 models, which are licensed under the [AGPL-3.0 and Enterprise Licenses](https://www.ultralytics.com/license).


## 📖 Resources

 - [Code In a Jiffy - Build an AI/ML Football Analysis system with YOLO, OpenCV, and Python](https://youtu.be/neBZ6huolkg?si=ZEgoreaHGE6YniXN)
 - [Roboflow - Football AI Tutorial: From Basics to Advanced Stats with Python](https://youtu.be/aBVGKoNZQUw?si=DEb1BbARQBrd87Ez)
 - [DonsetPG - narya](https://github.com/DonsetPG/narya)
 - [PiotrGrabysz - PitchGeometry](https://github.com/PiotrGrabysz/PitchGeometry) 
 - "Automatic Team Assignment and Jersey Number Recognition in Football Videos" by Ragd Alhejaily et al. (2022).
