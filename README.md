# ByteTrack: Multi-Object Tracking by Associating Every Detection Box

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Pytorch](https://img.shields.io/badge/PyTorch-1.7+-ee4c2c.svg)](https://pytorch.org/get-started/locally/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A PyTorch implementation of ByteTrack, a simple and effective multi-object tracking algorithm that associates every detection box instead of only the high-score ones.

## 📖 Overview

ByteTrack is a state-of-the-art multi-object tracker that achieves high performance by associating every detection box, including low-score ones, through byte-style data association. This approach significantly reduces missed detections and improves tracking consistency.

**Key Features:**
- ✅ Simple and effective data association
- ✅ No extra training required - works with any detector
- ✅ Real-time performance capable
- ✅ Handles occlusions and missing detections effectively

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/your-username/bytetrack.git
cd bytetrack