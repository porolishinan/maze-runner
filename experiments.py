import csv
import os
from train import train_agent, evaluate_agent

RUNS = 5

experiments = [

    {
        "name": "Baseline",
        "params": {}
    },

    {
        "name": "Higher Step Penalty",
        "params": {
            "step_reward": -2
        }
    },

    {
        "name": "Higher Wall Penalty",
        "params": {
            "wall_penalty": -20
        }
    },

    {
        "name": "Higher Learning Rate",
        "params": {
            "learning_rate": 0.2
        }
    },

    {
        "name": "Lower Discount Factor",
        "params": {
            "discount_factor": 0.9
        }
    },

    {
        "name": "Faster Epsilon Decay",
        "params": {
            "epsilon_decay": 0.99
        }
    }

]

results = []

for experiment in experiments:

    print("\nRunning:", experiment["name"])

    run_success_rates = []
    run_evaluation_success = []
    run_evaluation_steps = []

    for run in range(RUNS):

        print(f"  Run {run + 1}/{RUNS}")

        # Train agent
        agent, rewards, steps, success, untrained_path = train_agent(
            **experiment["params"]
        )

        # Calculate training success rate
        training_success_rate = (sum(success) / len(success)) * 100

        run_success_rates.append(training_success_rate)

        # Evaluate trained agent
        path = evaluate_agent(agent)

        evaluation_success = path[-1] == agent.env.goal
        evaluation_steps = len(path) - 1

        run_evaluation_success.append(evaluation_success)
        run_evaluation_steps.append(evaluation_steps)

    # Calculate average results
    results.append({
        "name": experiment["name"],
        "training_success_rate": sum(run_success_rates) / RUNS,
        "evaluation_success": all(run_evaluation_success),
        "evaluation_success_rate": (
            sum(run_evaluation_success) / RUNS
        ) * 100,
        "evaluation_steps": sum(run_evaluation_steps) / RUNS
    })

print("\nAVERAGE EXPERIMENT RESULTS")
print("-" * 90)

print(
    f"{'Experiment':<25}"
    f"{'Avg Train Success':>20}"
    f"{'Eval Success Rate':>20}"
    f"{'Avg Eval Steps':>18}"
)

for result in results:

    print(
        f"{result['name']:<25}"
        f"{result['training_success_rate']:>19.2f}%"
        f"{result['evaluation_success_rate']:>19.2f}%"
        f"{result['evaluation_steps']:>17.2f}"
    )

# Save experiment results
os.makedirs("results", exist_ok=True)

with open("results/experiment_results.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "name",
            "training_success_rate",
            "evaluation_success",
            "evaluation_success_rate",
            "evaluation_steps"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nExperiment results saved successfully!")