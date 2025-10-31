Project defining knowledge gaps and exploring possible methods to detect them in DL models. DL models can be overconfident and always output something, even if they don't know what they're processing (e.g.: input outside their training domain). Could there be a way to tell when these models don't know, i.e. have a gap in their knowledge?

We explored different methods:
1. Inconsistency between different agents.
2. Looking into the models' gradient patterns.
3. Changing model's objective and activiation function.

The folder 'documents' has a summary report of the project, connecting each section with its "code folder" in the repo, along with other documents with results and ideas that emerged along the project developemnt.