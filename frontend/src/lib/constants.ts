export const APP_NAME = "GitRisk";

export const README_URL =
  "https://github.com/onlynishadd/GitRisk#readme";

export const RUN_IT_YOURSELF_URL =
  "https://github.com/onlynishadd/GitRisk#quickstart";

export const EVALUATION_GUIDE_URL =
  "https://github.com/onlynishadd/GitRisk#evaluation-method";

export const REPO_URL_PATTERN = /^https:\/\/github\.com\/[\w.-]+\/[\w.-]+$/;

export const INITIAL_SAVED_REPOS = 6;
export const RESULTS_PAGE_SIZE = 100;

export const DOCKER_RUN_COMMAND = `cp .env.example .env
docker compose up --build`;

export const CLI_RUN_COMMAND = `pip install -r requirements.txt
uvicorn backend.api.main:app --reload`;
