form Detect speech-only intervals
    comment Sound file extension:
        optionmenu file_type: 1
        option .wav
        option .mp3
        option .aiff
    real minimum_pitch 50
    real time_step 0
    real silence_threshold -45
    real min_silent_duration 0.25
    real min_sounding_duration 0.75
    real pad_seconds 0.05
    sentence speech_label speech
    sentence silence_label {SIL}
    sentence input_directory /Users/lucdenardi/Desktop/lecture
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
    sound_start = Get start time
    sound_end = Get end time

    selectObject: "Sound " + soundname$
    tg = To TextGrid (silences): minimum_pitch, time_step, silence_threshold, min_silent_duration, min_sounding_duration, "silent", "sounding"

    # Collect padded boundaries around every "sounding" interval before mutating tier 1
    selectObject: tg
    n_orig = Get number of intervals: 1
    num_bounds = 0
    for k from 1 to n_orig
        selectObject: tg
        lbl$ = Get label of interval: 1, k
        if lbl$ == "sounding"
            t1 = Get start time of interval: 1, k
            t2 = Get end time of interval: 1, k

            p1 = t1 - pad_seconds
            if p1 < sound_start
                p1 = sound_start
            endif

            p2 = t2 + pad_seconds
            if p2 > sound_end
                p2 = sound_end
            endif

            if p1 > sound_start and p1 < sound_end
                num_bounds = num_bounds + 1
                bound_t[num_bounds] = p1
            endif
            if p2 > sound_start and p2 < sound_end
                num_bounds = num_bounds + 1
                bound_t[num_bounds] = p2
            endif
        endif
    endfor

    selectObject: tg
    for b from 1 to num_bounds
        Insert boundary: 1, bound_t[b]
    endfor

    # Relabel intervals after boundary insertion
    # Note: any interval overlapping a padded speech span will be marked speech_label$ if needed,
    # or keep standard sounding/silent classification:
    selectObject: tg
    n_intervals = Get number of intervals: 1
    for k from 1 to n_intervals
        selectObject: tg
        lbl$ = Get label of interval: 1, k
        if lbl$ == "sounding"
            Set interval text: 1, k, speech_label$
        elsif lbl$ == "silent"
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