import argparse


def main():
    parser = argparse.ArgumentParser(prog="scigent")
    parser.add_argument("question", help="pergunta de pesquisa")
    parser.add_argument("--terms", help="termos em inglês (pula a IA)")
    args = parser.parse_args()
    print("pergunta:", args.question)
    print("termos:  ", args.terms)


if __name__ == "__main__":
    main()