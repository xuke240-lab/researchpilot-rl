from researchpilot_rl.train.sft import train

if __name__ == "__main__":
    print(train(output="experiments/sft_smoke", steps=20, accumulation=1))
