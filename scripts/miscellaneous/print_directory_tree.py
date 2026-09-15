from directory_tree import DisplayTree

def main():
    customPath = "../.."
    rep_str = DisplayTree(customPath, stringRep=True, showHidden=True, ignoreList=['.vscode', '.git'])
    with open("./directory_tree.txt", mode='w', encoding='utf-8') as f:
        f.write(rep_str)

if __name__ == "__main__":
    main()