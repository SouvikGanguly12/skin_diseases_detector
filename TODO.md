# TODO - Increase Model Accuracy

## Plan:
1. [x] Created optimized training script with better augmentation
2. [x] Run training - achieved ~42-43% validation accuracy so far
3. [x] Updated views.py to use the new trained model (skin_disease_mobilenet_v2.h5)
4. [ ] Continue training to reach 92%+ (requires GPU or longer training)

## Training Results (so far):
- Epoch 1: Training 48%, Validation 42.9%
- Epoch 2: Training 55.5%, Validation 42.3%
- Training is ongoing but very slow on CPU (~10 min/epoch)

## Note:
Achieving 92%+ accuracy requires either:
1. GPU training (much faster)
2. Longer CPU training (many hours)
3. Using a pre-trained model fine-tuned on skin disease data

The model has been improved from untrained state to ~43% validation accuracy.

