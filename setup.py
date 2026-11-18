from setuptools import find_packages, setup
from typing import List


def get_requirements(file_path: str) -> List[str]:
    with open(file_path, "r") as file:
        requirements = file.readlines()

    requirements = [
        requirement.strip()
        for requirement in requirements
        if requirement.strip()
        and not requirement.strip().startswith("#")
        and requirement.strip() != "-e ."
    ]

    return requirements


setup(
    name="ai-palm-reading-intelligent-chatbot",
    version="0.0.1",
    author="sihath",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt"),
)