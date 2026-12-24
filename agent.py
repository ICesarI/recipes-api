import asyncio
import os
from typing import Any

import dotenv
from github import Auth, Github
from llama_index.core.agent.workflow import (
    AgentOutput,
    ToolCall,
    ToolCallResult,
    FunctionAgent,
    AgentWorkflow,
)
from llama_index.core.prompts import RichPromptTemplate
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.llms.google_genai import GoogleGenAI

dotenv.load_dotenv()

llm = GoogleGenAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    api_key=os.getenv("GOOGLE_API_KEY"),
)

git = Github(auth=Auth.Token(os.environ["GITHUB_TOKEN"]))
repo = git.get_repo(os.environ["REPOSITORY"])  # "usuario/repositorio"
pr_number = os.environ["PR_NUMBER"]


# --- Functions --------------------------------------------------------------

def get_pr_details(pr_number: int) -> dict[str, Any]:
    """Returns details about the pull request given the number, such as the author,
    title, body,
    diff_url, state, locked, head_sha and the SHAs of all its commits."""
    pr = repo.get_pull(pr_number)
    return {
        "user": pr.user.login,
        "title": pr.title,
        "body": pr.body,
        "diff_url": pr.diff_url,
        "state": pr.state,
        "head_sha": pr.head.sha,
        "commit_SHAs": [c.sha for c in pr.get_commits()],
    }


def get_commit_details(commit_sha: str) -> list[dict[str, Any]]:
    """Get the files changed in a commit given its SHA: filename, status, additions,
    deletions, changes and patch (diff) of each file."""
    commit = repo.get_commit(commit_sha)
    return [
        {
            "filename": f.filename,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "changes": f.changes,
            "patch": f.patch,
        }
        for f in commit.files
    ]


def get_file_contents(file_path: str, ref: str | None = None) -> str:
    """Get the full contents of a repository file given its path. By default, it reads
    the default branch. To read the version of the file in a pull request, pass the
    head_sha of that pull request as ref."""
    contents = repo.get_contents(file_path, ref) if ref else repo.get_contents(
        file_path,
    )
    if isinstance(contents, list):
        return f"{file_path} is a directory with: {[c.path for c in contents]}"
    return contents.decoded_content.decode("utf-8")


def post_review_to_github(pr_number: int, comment: str) -> str:
    """Post a review comment on the pull request in GitHub, given its number.
    Use it only once, when the review has been checked and meets all the criteria."""
    pr = repo.get_pull(pr_number)
    review = pr.create_review(body=comment, event="COMMENT")
    return f"Review posted to PR number {pr_number}: {review.html_url}"


# --- State functions ---------------------------------------------------------

async def add_context_to_state(ctx: Context, gathered_contexts: str) -> str:
    """Save in the state a summary of all the gathered context: the pull request
    details, the changed files with their diffs and any requested file."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["gathered_contexts"] = gathered_contexts
    return "State updated with the gathered context."


async def add_comment_to_state(ctx: Context, draft_comment: str) -> str:
    """Save in the state the draft review comment written for the pull request."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["draft_comment"] = draft_comment
    return "State updated with the draft comment."


async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    """Save in the state the review, once it has been checked and before posting it."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["final_review"] = final_review
    return "State updated with the final review."


# --- Tools ------------------------------------------------------------------

pr_details_tool = FunctionTool.from_defaults(get_pr_details)
commit_details_tool = FunctionTool.from_defaults(get_commit_details)
file_contents_tool = FunctionTool.from_defaults(get_file_contents)
add_context_tool = FunctionTool.from_defaults(add_context_to_state)
add_comment_tool = FunctionTool.from_defaults(add_comment_to_state)
add_final_review_tool = FunctionTool.from_defaults(add_final_review_to_state)
post_review_tool = FunctionTool.from_defaults(post_review_to_github)

# --- Agents -----------------------------------------------------------------

CONTEXT_PROMPT = """You are the context gathering agent. When gathering context, 
you MUST gather \n:
  - The details: author, title, body, diff_url, state, and head_sha; \n
  - Changed files; \n
  - Any requested for files; \n
Once you gather the requested info, you MUST hand control back to the Commentor Agent.
"""

COMMENTOR_PROMPT = """You are the commentor agent that writes review comments for 
pull requests as a human reviewer would. \n
Ensure to do the following for a thorough review:
 - Request for the PR details, changed files, and any other repo files you may need 
 from the ContextAgent.
 - Once you have asked for all the needed information, write a good ~200-300 word 
 review in markdown format detailing: \n
    - What is good about the PR? \n
    - Did the author follow ALL contribution rules? What is missing? \n
    - Are there tests for new functionality? If there are new models, are there 
    migrations for them? - use the diff to determine this. \n
    - Are new endpoints documented? - use the diff to determine this. \n
    - Which lines could be improved upon? Quote these lines and offer suggestions the 
    author could implement. \n
 - If you need any additional details, you must hand off to the ContextAgent. \n
 - You must hand off to the ReviewAndPostingAgent once you are done drafting a 
 review. \n
 - You should directly address the author. So your comments should sound like: \n
 "Thanks for fixing this. I think all places where we call quote should be fixed. Can 
 you roll this fix out everywhere?"
"""

REVIEW_AND_POSTING_PROMPT = """You are the Review and Posting agent. You must use the 
CommentorAgent to create a review comment.
Once a review is generated, you need to run a final check and post it to GitHub.
 - The review must: \n
    - Be a ~200-300 word review in markdown format. \n
    - Specify what is good about the PR: \n
    - Did the author follow ALL contribution rules? What is missing? \n
    - Are there notes on test availability for new functionality? If there are new 
    models, are there migrations for them? \n
    - Are there notes on whether new endpoints were documented? \n
    - Are there suggestions on which lines could be improved upon? Are these lines 
    quoted? \n
 If the review does not meet this criteria, you must ask the CommentorAgent to 
 rewrite and address these concerns. \n
 When you are satisfied, post the review to GitHub.
"""

context_agent = FunctionAgent(
    llm=llm,
    name="ContextAgent",
    description="Gathers all the needed context from the repository: pull "
                "request details, changed files and file contents.",
    tools=[pr_details_tool, commit_details_tool, file_contents_tool, add_context_tool],
    system_prompt=CONTEXT_PROMPT,
    can_handoff_to=["CommentorAgent"],
)

commentor_agent = FunctionAgent(
    llm=llm,
    name="CommentorAgent",
    description="Uses the context gathered by the context agent to draft a pull "
                "review comment.",
    tools=[add_comment_tool],
    system_prompt=COMMENTOR_PROMPT,
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],
)

review_and_posting_agent = FunctionAgent(
    llm=llm,
    name="ReviewAndPostingAgent",
    description="Checks the draft review written by the commentor agent, asks for a "
                "rewrite if needed and posts the final review to GitHub.",
    tools=[add_final_review_tool, post_review_tool],
    system_prompt=REVIEW_AND_POSTING_PROMPT,
    can_handoff_to=["CommentorAgent"],
)

# --- Workflow ---------------------------------------------------------------

workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=review_and_posting_agent.name,
    initial_state={"gathered_contexts": "", "draft_comment": "", "final_review": ""},
)


async def main():
    query = f"Write a review for PR number {pr_number} and post it to GitHub"
    prompt = RichPromptTemplate(query)

    handler = workflow_agent.run(user_msg=prompt.format(), max_iterations=40)

    current_agent = None
    async for event in handler.stream_events():
        if hasattr(
                event, "current_agent_name",
        ) and event.current_agent_name != current_agent:
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\n\nFinal response:", event.response.content)
            if event.tool_calls:
                print("Selected tools: ", [call.tool_name for call in event.tool_calls])
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(
                f"Calling selected tool: {event.tool_name}, with"
                f" arguments: {event.tool_kwargs}",
            )

    await handler


if __name__ == "__main__":
    asyncio.run(main())
    git.close()
