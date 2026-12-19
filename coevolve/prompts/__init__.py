def read_prompt(path):
    return path.read_text().removeprefix("> [!NOTE]\n> This is an example prompt.\n\n")
