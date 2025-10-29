import argparse

import modal


def main():
    parser = argparse.ArgumentParser(description='Retrieve results from function calls')
    parser.add_argument('-f', '--filepath', type=str)
    args = parser.parse_args()

    with open(args.filepath, 'r') as f:
        fcs = [modal.FunctionCall.from_id(line.strip()) for line in f]
    results = modal.FunctionCall.gather(*fcs)

    for i, result in enumerate(results):
        prompt, text_output = result['prompt'], result['output']
        print(f"{i}. Prompt[:20]: {prompt[:20]}\nOutput: {text_output} {len(text_output)}\n\n")

if __name__ == "__main__":
    main()
