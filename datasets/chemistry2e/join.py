FILENAME = "./chemistry2e_full.md"
PERMISSIONS = "w"
def read_file(filename):
    print(f"reading file {filename}")
    with open(filename) as file:
        part = file.read()
    return part
def main():
    files = [
        "./chemistry2e.md",
        "./chemistry2e201500 (1).md",
        "./chemistry2e501800.md",
        "./chemistry2e8011221.md",
    ]
    filetext = [read_file(file) for file in files]
    fulltext = "/n".join(filetext)
    with open(FILENAME, PERMISSIONS) as book:
        wb = book.write(fulltext)
    print(f"{wb} bytes written")


if __name__ == "__main__":
    main()
