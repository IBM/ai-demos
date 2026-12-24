# Jupyter Notebook Demo on Red Hat OpenShift AI

This demo shows how to use Jupyter Notebook as an interactive development
environment in Red Hat OpenShift AI (RHOAI). It is intended for users who are
new to OpenShift AI and want to create, run, and modify a notebook inside a
project workbench.

## Overview

A workbench provides a JupyterLab environment backed by a notebook image,
compute resources, and persistent storage. In this demo you will:

1. Create a data science project.
2. Create a Jupyter workbench.
3. Open JupyterLab and run the sample notebook.
4. Modify a cell and re-run it to see the updated result.
5. Stop the workbench when you are finished.

## Prerequisites

- Access to a Red Hat OpenShift AI installation.
- Permission to create a data science project and a workbench.
- The sample notebook in this directory:
  [`jupyter-notebook-demo.ipynb`](jupyter-notebook-demo.ipynb).

## Steps

### 1. Create a data science project

1. Open the Red Hat OpenShift AI dashboard.
2. Select **Data science projects**.
3. Click **Create data science project**.
4. Enter a name and, optionally, a description.
5. Click **Create**.

### 2. Create a Jupyter workbench

1. Open the project you created.
2. On the **Workbenches** tab, click **Create workbench**.
3. Enter a workbench name, for example `jupyter-notebook-demo`.
4. Select a Jupyter notebook image, such as the standard data science or
   minimal Python notebook image available in your environment.
5. Select a container size that is available in your environment. The
   smallest size is sufficient for this demo.
6. Create or select persistent storage so that notebook files are retained
   when the workbench is stopped and restarted.
7. Click **Create workbench**.

Wait until the workbench status shows that it is running.

### 3. Open JupyterLab

1. Click the workbench name or its external-link icon to open JupyterLab.
2. Sign in if prompted and allow the notebook server to start.
3. Upload [`jupyter-notebook-demo.ipynb`](jupyter-notebook-demo.ipynb) to
   JupyterLab, or clone this repository from a JupyterLab terminal and open
   the notebook from `openshift-ai-demos/jupyter-notebook/`.

### 4. Run the sample notebook

1. Open `jupyter-notebook-demo.ipynb`.
2. Select **Run > Run All Cells**, or run each cell with **Shift+Enter**.
3. Confirm that the notebook prints the Python version, creates a small
   table, and trains and evaluates a simple Iris classifier.

The sample uses only data included with scikit-learn, so it does not require
a separate dataset download.

### 5. Modify and re-run a cell

Try one or more of the following changes, then re-run the affected cells:

- Change `test_size` in the train/test split.
- Change `n_estimators` in the random forest classifier.
- Add a cell that prints another summary of the dataset.

Compare the new accuracy and output with the previous run. This illustrates
the interactive development workflow provided by Jupyter Notebook.

### 6. Save your work and stop the workbench

1. Save the notebook in JupyterLab.
2. Return to the OpenShift AI dashboard.
3. Open the project and stop the workbench from the **Workbenches** tab.

Stopping the workbench releases its compute resources. Files saved on the
attached persistent storage remain available when the workbench is restarted.

## Expected result

You have a running Jupyter workbench in a data science project, a sample
notebook that executes successfully, and an understanding of how to modify
and re-run notebook cells interactively.

## Cleanup

If the demo project is no longer needed, delete the workbench and then delete
the data science project from the OpenShift AI dashboard. Deleting persistent
storage permanently removes files stored only on that volume, so copy any
notebooks you want to keep before deleting it.

