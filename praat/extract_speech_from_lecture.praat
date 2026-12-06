form Extracting speech intervals from lecture TextGrid
	comment Tier containing speech labels (1 for lecture_extract output):
		integer target_tier 1
	comment Sound file extension:
		optionmenu file_type: 1
		option .wav
		option .mp3
		option .aiff
	sentence Speech_label speech
	sentence Output_directory ./output/
	sentence Input_directory ./audio/
endform

output_dir$ = output_directory$
if right$ (output_dir$, 1) <> "/"
    output_dir$ = output_dir$ + "/"
endif
createDirectory: output_dir$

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

    gridfile$ = directory$ + soundname$ + ".TextGrid"

    if fileReadable (gridfile$)
        Read from file: gridfile$
        selectObject: "TextGrid " + soundname$
        number_tiers = Get number of tiers

        if target_tier < 1 or target_tier > number_tiers
            appendInfoLine: "Skipping ", soundname$, ": target_tier (", target_tier, ") out of range 1..", number_tiers
        else
            number_intervals = Get number of intervals: target_tier
            utterance_index = 1

            for k from 1 to number_intervals
                selectObject: "TextGrid " + soundname$
                label$ = Get label of interval: target_tier, k
                t_start = Get start time of interval: target_tier, k
                t_end = Get end time of interval: target_tier, k

                if label$ == speech_label$ and t_end > t_start
                    selectObject: "Sound " + soundname$
                    partial_sound = Extract part: t_start, t_end, "rectangular", 1.0, "no"

                    file_name$ = "DATA_" + soundname$ + "_" + string$(utterance_index) + ".wav"
                    Save as WAV file: output_dir$ + file_name$

                    resultfile$ = output_dir$ + "DATA_" + soundname$ + "_" + string$(utterance_index) + ".txt"
                    writeFile: resultfile$, label$ + " "

                    removeObject: partial_sound
                    utterance_index = utterance_index + 1
                endif
            endfor

            appendInfoLine: "Processed ", filename$, ": extracted ", utterance_index - 1, " speech segments"
        endif

        removeObject: "TextGrid " + soundname$
    else
        appendInfoLine: "Skipping ", filename$, ": missing TextGrid ", gridfile$
    endif

    removeObject: "Sound " + soundname$
endfor

removeObject: fileListObj
