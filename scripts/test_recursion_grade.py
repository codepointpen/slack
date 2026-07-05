from second_brain_ta.env_loader import load_dotenv

load_dotenv()

from second_brain_ta.agent import SecondBrainTA

submission = """The definition of a recursive function is typically divided into two parts: one or more base case(s) and one or more recursive case(s).[10] This structure mirrors the logic of mathematical induction, which is a proof technique where proving the base case(s) and the inductive step ensures that a given theorem holds for all valid inputs.
Base case
The base case specifies input values for which the function can provide a result directly, without any further recursion.[11] These are typically the simplest or smallest possible inputs (which can be solved trivially), allowing a computation to terminate. Base cases are essential because they prevent infinite regress. In other words, they define a stopping condition that terminates the recursion.
An example is computing the factorial of an integer n, which is the product of all integers from 0 to n. For this problem, the definition 0! = 1 is a base case. Without it, the recursion may continue indefinitely, leading to non-termination or even stack overflow errors in actual implementations.
Designing a correct base case is crucial for both theoretical and practical reasons. Some problems have a natural base case (e.g., the empty list is a base case in some recursive list-processing functions), while others require an additional parameter to provide a stopping criterion (e.g., using a depth counter in recursive tree traversal).
In recursive computer programming, omitting the base case or defining it incorrectly may result in unintended infinite recursion. In a study, researchers showed that many students struggle to identify appropriate base cases.[11]
Recursive case
The recursive case describes how to break down a problem into smaller sub-problems of the same form.[11] Each recursive step transforms the input so that it approaches a base case, ensuring progress toward termination. If the reduction step fails to progress toward a base case, the algorithm can get trapped in an infinite loop.
In the factorial example, the recursive case is defined as: n!=n*(n-1)!, for n>0. Here, each invocation of the function decreases the input n by 1. Thus, it ensures that the recursion eventually reaches the base case of n=0.
The recursive case is analogous to the inductive step in a proof by induction: it assumes that the function works for a smaller instance and then extends this assumption to the current input."""

agent = SecondBrainTA.from_environment()
print("length:", len(submission))
response = agent.handle(f"grade recursion :: discipline=cs; {submission}")
print(response.splitlines()[2])
print(response.splitlines()[3])
