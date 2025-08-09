# Setup Instructions

## Prerequisites

1. **Python 3.8+** with PyTorch 2.0+
2. **Apple Silicon Mac** (for MPS acceleration) or CUDA-capable GPU
3. **API Credentials** (see below)

## API Credentials Setup

### 1. Kaggle API
- Go to [Kaggle Account Settings](https://www.kaggle.com/settings/account)
- Click "Create New API Token" to download `kaggle.json`
- Extract your username and key from the file

### 2. Hugging Face Hub Token
- Go to [Hugging Face Tokens](https://huggingface.co/settings/tokens)
- Create a new token with "Read" permissions
- Copy the token (starts with `hf_`)

### 3. Weights & Biases (Optional)
- Go to [W&B Authorize](https://wandb.ai/authorize)
- Copy your API key

## Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/StartZero0/AI-project.git
   cd AI-project
   ```

2. **Create environment file:**
   ```bash
   cp .env.example .env
   ```

3. **Edit `.env` with your credentials:**
   ```bash
   KAGGLE_USERNAME=your_actual_username
   KAGGLE_KEY=your_actual_key
   HUGGINGFACE_HUB_TOKEN=hf_your_actual_token
   WANDB_API_KEY=your_actual_wandb_key
   ```

4. **Install dependencies:**
   ```bash
   pip install torch torchvision transformers diffusers accelerate
   pip install scikit-learn numpy pandas tqdm pillow
   pip install kagglehub wandb
   ```

## Running the Pipeline

### Quick Test
```bash
python test_full_pipeline.py
```

### Individual Components
```bash
python test_stage1.py  # Concept discovery
python test_stage2.py  # Sparse gating  
python test_stage3.py  # Generative modeling
```

## Expected Output

The pipeline will:
1. Download Flickr30k dataset from Kaggle
2. Extract CLIP features from real images/captions
3. Train concept discovery with numerical stabilization
4. Learn sparse concept gating with Gumbel-Top-K
5. Generate images using SD-2.1 with concept conditioning

## Troubleshooting

### MPS Issues
- Set `PYTORCH_ENABLE_MPS_FALLBACK=1` environment variable
- Some operations automatically fall back to CPU for numerical stability

### Memory Issues
- Reduce batch size in config
- Use development mode with smaller subset

### API Rate Limits
- Kaggle: 20 downloads per day
- Hugging Face: Usually no limits for model downloads

## Hardware Requirements

- **Minimum**: 16GB RAM, Apple M1/M2 or GTX 1080
- **Recommended**: 32GB RAM, Apple M2 Pro/Max or RTX 3080+
- **Storage**: ~10GB for models and datasets
