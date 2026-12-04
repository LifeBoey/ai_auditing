# ASR Annotation: User Guide

This guide shows you how to **check speech labels for mistakes** and how to **create labels for audio that has none**, using the ASR annotation web app. You don't need any technical knowledge to follow it.

> If you set up or tune the app, read the [Developer Guide](DEV_GUIDE.md) after this one.

---

## 1. What this is

A *label* is the written text of what is said in an audio clip. Speech datasets need correct labels, but labels are often written by hand and contain mistakes, and some audio has no labels at all.

This app uses several speech recognition models to listen to every clip. Comparing what the models hear lets it:

- **Check labels**: point out the labels that are probably wrong, so you only listen to the suspicious ones.
- **Create labels**: write labels automatically where the models agree, and ask you only about the clips where they don't.

### Four ideas you need

| Idea | What it means |
|---|---|
| **Dataset** | A collection of audio clips, plus its labels if it has them. Datasets are set up for you and picked from a list. |
| **Labels** | The written text for each clip: one line per clip, giving the clip's name and what is said. |
| **Models** | The speech recognition programs that listen to the audio. The app uses two or more and compares them. |
| **Run** | One job on one dataset, for example "Check labels on the March calls". A run remembers its progress, so you can stop and come back later. |

---

## 2. Open the app

1. Open your web browser.
2. Go to the address you were given for the app.
3. You land on the home page, titled **What would you like to do?**

If the page doesn't open, ask whoever set up the app for you. Starting the app is covered in the [Developer Guide](DEV_GUIDE.md).

### Finding your way around

The menu at the top of every page has:

- **Home**: start a new job, or continue one of **Your runs**.
- **Labels page**: every set of labels the app has created (section 5).
- **Datasets**: the datasets the app knows about.
- **Connections**: used by whoever set up the app. You can ignore it.

While a step is working, a small **Running** marker appears at the top. Click it to go back to that run.

---

## 3. Check labels

**Use this when** a dataset already has labels and you want to find the wrong ones.

On the home page, click the **Check labels** card. A run has four steps, listed down the left of the page. Each step shows its status: **Not started**, **Running…**, **Done**, **Waiting**, **Failed** or **Out of date**. You can click any step to go back to it.

### Step 1: Choose dataset

1. Pick your dataset from the list. Datasets without labels are greyed out, because there is nothing to check.
2. Click **Start →**.

The app checks that it can reach the audio, then moves on. You'll see how many audio clips and labels the dataset has.

> A run always stays on the dataset you chose. To check a different dataset, start a new run from the home page.

### Step 2: Transcribe

Here, each model listens to every clip and writes down what it hears.

1. Check **Language of the audio**. It is English unless you change it. If the audio is in another language, pick it from the list (or choose **Another language** and type its code, if you know it). Choose **Detect automatically** only if you don't know the language: the app works better when it's told.
2. Look at the list of models. Usually it's already filled in for you.
   - A **green dot** means the model is ready. A **red dot** means it can't be used: it isn't answering, or it doesn't understand the language you chose. Hover over the dot to see why.
   - You need **at least two** models. **Three or more is better**, because with only two, a disagreement can't be settled by a vote.
   - To add a model, click **+ Add model** and click one in the list. Greyed-out models don't understand the language you chose. To remove a model, click **✕** next to it.
3. Click **Transcribe with N models**.
4. Wait. The progress line shows which model is working and how many clips it has done. This is the slowest step: it can take minutes to hours, depending on how much audio there is.

When it's done, each model shows **✓ N clips**.

> The app remembers what each model heard for each dataset. If you, or anyone else, run a job on the same dataset again with the same models and language, this step is instant, and the button says **All labels ready**.

> The first clip for each model can take a while: the model is being started. The rest go faster.

### Step 3: Find errors

Here the app compares each label with what the models heard and flags the labels that look wrong.

1. Click **Find errors**.
2. When it finishes, you see:
   - **X of Y labels flagged**: how many look wrong.
   - **Most suspicious**: the worst ones, with the label, what the models heard, and *why* each was flagged.
     - **Red words** are in the label, but no model heard them.
     - **Amber words** were heard by the models, but are missing from the label.

You don't need to change anything under **Advanced settings**. The defaults are a good starting point.

### Step 4: Review

Here you listen to the flagged clips and decide for yourself. The review page opens inside the step. Click **Open in a new tab ↗** if you'd like more room.

1. Clips are listed **worst first**. For each one, play the audio and compare it with the label.
2. Mark each label as **correct**, **wrong** or **unsure**.
3. Use the **Show** filter to see *flagged only*, *not yet reviewed* and so on.
4. When you're done, click **Export verdicts CSV** to save your decisions as a file.

Keyboard shortcuts: **j** / **k** go to the next / previous clip, **p** plays and pauses, **r** replays, and **1** / **2** / **3** mark it correct / wrong / unsure.

> Your marks are kept in this browser while you work. They are only saved as a file when you click **Export verdicts CSV**. Export before you clear your browser or switch to another computer.

---

## 4. Create labels

**Use this when** you have audio but no labels. The models label the clips they agree on, and you label the rest.

On the home page, click the **Create labels** card. A run has five to seven steps: **Save to ClearML** and **Check accuracy** only appear for some datasets.

### Step 1: Choose dataset

Pick your dataset and click **Start →**, as for checking labels.

### Step 2: Transcribe

This works exactly as in step 2 of **Check labels** (section 3). Check the language and the models (at least two, three or more is better), then click **Transcribe with N models** and wait.

### Step 3: Prepare the annotation queue

Here the app sorts every clip by how much the models agree.

1. Click **Prepare the queue**.
2. You see three numbers:
   - **Accepted automatically**: every model agreed, so the app wrote the label itself. You don't need to do anything with these.
   - **Quick review: pick the right word**: the models disagreed on one or two words. You just pick which word is right.
   - **Type it out: too many disputed words**: the models disagreed too much. You type the label, starting from the models' best guess.

The line underneath tells you how many clips need a person. It also says how many **spot checks** there are: a few of the automatically accepted clips, picked at random, that a person checks too. They tell you how accurate the automatic labels are, which matters most when there are no labels to compare against.

### Step 4: Annotate

This is where you do the work. The annotation page opens inside the step.

For each clip in the queue:

1. Play the audio.
2. Look at the sentence. Some words have choices:
   - **Highlighted** words are where the models disagree. Listen carefully and click the right one.
   - **Faint** words are where most models agree. Change them only if they're wrong.
3. If none of the choices is right, type the correct text in the **Annotation** box.
4. Click **Submit** (or press **Ctrl + Enter**). The clip is marked **Submitted ✓**.

Some clips are marked **spot check**. The models agreed on these, so the sentence has no choices. Listen, fix the text in the **Annotation** box if anything is wrong, and click **Submit** either way. Please check them honestly: they are how the app measures the labels nobody listened to.

Keyboard shortcuts: **j** / **k** go to the next / previous clip, **p** plays and pauses, **r** replays.

The bar at the top shows how many clips you've done. Your work is **saved to the server** when you click **Save progress**, and also when you leave the step, so you can stop and come back later.

When you've finished (or done as much as you want to), click **Save and finish →**.

> You don't have to annotate every clip. The next step lets you decide what to do with the ones you skipped.

### Step 5: Finish

Here the app combines the labels into the final set.

1. Check the note at the top: it says how many queued clips you annotated and how many are left.
2. Choose what to do with **Clips nobody annotated**:
   - **Use the models' vote**: fill them with the models' best guess. Every clip gets a label.
   - **Leave them out of the final set**: only labels the models agreed on, or that you wrote, are included.
   - **Stop: every queued clip must be annotated**: refuse to finish until you've done them all.
3. Click **Build the final labels**.

You see how many final labels there are, and where they came from: **accepted from the models**, **by you**, or **filled with the models' vote**.

Below that is the **spot check** result: how many spot-check clips were checked, how many you corrected, and the share of words that were wrong in the automatic labels. A low number means the automatic labels can be trusted. If it is high, tell whoever set up the app. Spot-check clips nobody checked keep their automatic label.

- Click **View them in the Labels page →** to listen to them and browse them (section 5).
- Click **Download (CSV)** to save them as a file.

> If you annotate more clips later, come back to this step and build the final labels again. The new set replaces the old one on the Labels page.

### Step 6: Save to ClearML (some datasets)

This step appears when the dataset is kept in ClearML, where the team's datasets are stored. It adds your final labels to the dataset as a new version, so everyone using the dataset can get them. Nothing already in the dataset is changed or removed.

1. Type a short **Message for the new version**, for example "Labels for the test split, March".
2. Click **Save to ClearML**.

When it's done, the step shows the new version's number. If you build the final labels again later, the step says **Out of date**: click **Save to ClearML** again to save the new labels as another version.

> If someone else added a newer version of the dataset after your run started, the step stops and tells you. Ask whoever set up the app what to do.

### Step 7: Check accuracy (some datasets)

This step only appears if the dataset *already* had labels, for example when you're trying the app out on audio whose labels you know. Click **Check accuracy** to see the **word error rate**: the share of words that differ from the known labels. Lower is better.

The table breaks it down by where each label came from, so you can see, for example, whether the automatically accepted labels were as accurate as yours.

---

## 5. Your labels

Every set of labels made by **Create labels** is kept on the **Labels page** (top menu). It stays there even if you delete the run that made it.

For each set you can:

- **View**: open the list of every clip and its label.
  - Click **▶** to play a clip.
  - Use the search box to find a word or a clip name.
  - Use the filter buttons to show only the labels **Accepted from the models**, **By a person**, or filled with the **Models' vote**.
- **Download**: save the labels as a CSV file.
- **Use them**: if the dataset had no labels, click **Add to <dataset>** to make these its labels. If it already had labels, click **Make a dataset from these** to create a new dataset with the same audio and these labels. Either way, you can then run **Check labels** on them.
- **Delete**: remove the set. A set that a dataset is using can't be deleted.

---

## 6. If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| A step says **Failed** | The step didn't finish. | Click **Show details** under the button to see the reason, then click the button to try again. If it fails again, send the details to whoever set up the app. |
| A step says **Out of date** | Something earlier in the run changed after this step ran, for example you added a model. Its results no longer match. | Click the step's button again to bring it up to date. |
| A step says **Waiting** | It needs an earlier step to be done first. | Go back to the earlier step (the message under the button says which). |
| The button is greyed out and says another step is running | The app runs one step at a time. | Wait for the other step to finish. The **Running** marker at the top takes you to it. |
| A model has a **red dot** | The model isn't answering, or doesn't understand the language you chose. | Hover over the dot to see which. Remove it and use another, or ask whoever set up the app. You need at least two working models. |
| A dataset is greyed out | **Check labels** needs a dataset that has labels. | Choose another dataset, or use **Create labels** first. |
| Your dataset isn't in the list | Nobody has added it yet. | Ask whoever set up the app to add it. |
| The audio won't play | The app can't reach the audio. | Ask whoever set up the app. |
| A step is very slow | Transcribing a lot of audio takes time. | Leave it running: you can close the page and come back. Click **Stop** if you need to cancel it. |
| Your review marks are gone | Review marks live in the browser until exported. | Always click **Export verdicts CSV** when you finish reviewing. |

To **delete a run**, click **🗑** next to it under **Your runs** on the home page. Labels already saved on the Labels page are kept.

---

## 7. Words used

| Word | Meaning |
|---|---|
| **Annotate** | To write or correct the label for a clip yourself. |
| **Annotation queue** | The clips the models couldn't agree on, waiting for a person. |
| **Clip** | One audio file. |
| **Dataset** | A collection of clips, plus its labels if it has them. |
| **Flagged** | Marked by the app as probably wrong. |
| **Label** | The written text of what is said in a clip. |
| **Model** | A speech recognition program that listens to audio and writes down what it hears. |
| **Models' vote** | The label you get by taking, word by word, what most models heard. |
| **Out of date** | A step's results were made before something earlier in the run changed. |
| **Run** | One job on one dataset, with its progress and results. |
| **Spot check** | A clip the models agreed on that a person checks anyway, to measure how accurate the automatic labels are. |
| **Verdict** | Your decision on a flagged label: correct, wrong or unsure. |
| **Word error rate** | The share of words that differ between two labels. 0% means identical. |
