# WalkTheStreets
This is a Computer Vision project designed to create an application usable on mobile devices to help estimate walkable regions and providing spoken cues for navigation for those who are visually impaired. This application is intended to be an additional tool that can supplement mobility aids, not a direct replacement for them. 

The main aspect of navigation issues for visually impaired people is the common day-to-day obstacles that are present on sidewalks, such as firehydrants, poles, chairs, bike racks, etc.

## Goals and Success Criteria

## Evaluation Plan and Baselines

## Safety Scope and Limitations

This tool is a **supplement to, not a replacement for**, a white cane or guide dog. It only reasons about what the camera sees (no guarantees for drop-offs, stairs down, or overhead hazards). When uncertain, it warns with caution rather than giving a directional recommendation.

## Key Features

## Tech Stack and Architecture

## ML Models and Pipelines
[TODO - Clarify if YOLOv8 is the version to use for the project, or use more updated models that have been released in recent years]

1. Object and Hazard Detection will utilize YOLOv8  for object tracking and classification. This is a lightweight model so it is helpful for it's responsiveness on a mobile device.

2. Ground Plane Estimation will be done using RANSAC to parse the camera depth maps or point fields that are applicable. This helps to then map clear walking trails for a user.

# Datasets

Two datasets used are the Google Research SANPO dataset and the Pedestrian Detection dataset. 

1. The first has a massive egocentric human-navigation video collection designed for assistive tracking tech. This provides 31-class panoptic segmentation labels and dense depth streams to train the system across urban parks and suburbs.

2. The second dataset has open-source benchmarking formats that fine-tunes the YOLOv8 layers specifically for tracking moving crowds and crossing pedestrians in dense urban centers.

## Getting Started
git clone <repo-url>
cd <repo>
pip install -r requirements.txt
.... [TODO]

# Testing and Performance
[TODO]

## References
- RANSAC, YOLOv8 (add links)
- PEDESTRIAN Dataset (2025), SANPO (https://github.com/n-aghaebrahim/Pedestrian-detection, https://github.com/google-research-datasets/sanpo_dataset)


