form Detect speech-only intervals
    comment Sound file extension:
        optionmenu file_type: 1
        option .wav
        option .mp3
        option .aiff
    real minimum_pitch 75
    real time_step 0
    real silence_threshold -25
    real min_silent_duration 0.25
    real min_sounding_duration 0.15
    sentence speech_label speech
    sentence silence_label
    sentence input_directory ./audio/
endform

directory$ = input_directory$
if right$ (directory$, 1) <> "/"
    directory$ = directory$ + "/"
endif

fileListObj = Create Strings as file list: "list", directory$ + "*" + file_type$
number_files = Get number of strings

for i from 1 to number_files
    selectObject: fileListObj
    filename$ = Get string: i
    Read from file: directory$ + filename$
    soundname$ = selected$ ("Sound")

    selectObject: "Sound " + soundname$
    tg = To TextGrid (silences): minimum_pitch, time_step, silence_threshold, min_silent_duration, min_sounding_duration, "silent", "sounding"

    selectObject: tg
    n_intervals = Get number of intervals: 1

    for k from 1 to n_intervals
        selectObject: tg
        lbl$ = Get label of interval: 1, k
        if lbl$ == "sounding"
            Set interval text: 1, k, speech_label$
        else
            Set interval text: 1, k, silence_label$
        endif
    endfor

    selectObject: tg
    Save as text file: directory$ + soundname$ + ".TextGrid"

    removeObject: tg
    removeObject: "Sound " + soundname$
    appendInfoLine: "Created TextGrid for: ", filename$
endfor

removeObject: fileListObj
