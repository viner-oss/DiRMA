from Utils.DiRMA_train_utils import TrainerConfig, DiRMAKFoldTrainer

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='D', help='Ablation mode: A/B/C/D/E/F')
    parser.add_argument('--mse', type=float, default=None, help='Override MSE weight')
    parser.add_argument('--timesteps', type=int, default=1000, help='Diffusion Timesteps')

    args = parser.parse_args()
    config = TrainerConfig(args)
    trainer = DiRMAKFoldTrainer(config)
    trainer.run()