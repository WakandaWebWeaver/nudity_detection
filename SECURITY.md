# Security

## Secret hygiene

- This repository previously included a committed `.face` mapping in `config/.config`, which contained calibration/training data.

- The file has been scrubbed from history using Git's `filter-repo`.  
  See https://github.com/newren/git-filter-repo for more information.

- It has also been added to `.gitignore` to prevent future commits.

- For future collaborators: please avoid committing `.face` args or credentials. Use `.env` files and add them to `.gitignore`.