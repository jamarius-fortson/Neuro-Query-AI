"""
NeuroQuery AI - Enterprise-Grade RAG Platform
Setup configuration for package installation and distribution.
"""
from setuptools import setup, find_packages
from pathlib import Path

# ==========================================
# Package Metadata
# ==========================================

VERSION = '1.0.0'
DESCRIPTION = 'Enterprise-Grade Retrieval-Augmented Generation Platform'
LONG_DESCRIPTION_PATH = Path(__file__).parent / 'README.md'

# Read long description from README
if LONG_DESCRIPTION_PATH.exists():
    LONG_DESCRIPTION = LONG_DESCRIPTION_PATH.read_text(encoding='utf-8')
else:
    LONG_DESCRIPTION = DESCRIPTION

# ==========================================
# Setup Configuration
# ==========================================

setup(
    name='neuroquery-ai',
    version=VERSION,
    author='NeuroQuery AI Team',
    author_email='contact@neuroquery.ai',
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type='text/markdown',
    url='https://github.com/YOUR_USERNAME/NeuroQuery-AI',
    project_urls={
        'Documentation': 'https://github.com/YOUR_USERNAME/NeuroQuery-AI#readme',
        'Source': 'https://github.com/YOUR_USERNAME/NeuroQuery-AI',
        'Tracker': 'https://github.com/YOUR_USERNAME/NeuroQuery-AI/issues',
    },
    packages=find_packages(exclude=[
        'tests*',
        'docs*',
        'examples*',
    ]),
    install_requires=[
        'python-dotenv>=1.0.0',
        'langchain>=0.1.0',
        'langchain-core>=0.1.0',
        'langchain-pinecone>=0.0.1',
        'langchain-huggingface>=0.0.1',
        'pinecone-client>=3.0.0',
        'PyMuPDF>=1.23.0',
        'sentence-transformers>=2.2.2',
        'ctransformers>=0.2.27',
        'flask>=3.0.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.4.0',
            'pytest-cov>=4.1.0',
            'black>=23.12.0',
            'flake8>=6.1.0',
        ],
        'cloud': [
            'langchain-openai>=0.0.5',
            'langchain-anthropic>=0.1.1',
        ],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    python_requires='>=3.10',
    entry_points={
        'console_scripts': [
            'neuroquery-index=store_index:main',
        ],
    },
    include_package_data=True,
    zip_safe=False,
    license='Apache-2.0',
    keywords='rag, llm, ai, machine-learning, nlp, langchain, pinecone, vector-database',
)
