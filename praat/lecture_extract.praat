form Detect speech-only intervals
    comment Sound file extension:
        optionmenu file_type: 1
        option .wav
        option .mp3
        option .aiff
    real minimum_pitch 100
    real time_step 0
    real silence_threshold -25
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
    orig_sound = Read from file: directory$ + filename$
    soundname$ = selected$ ("Sound")

    selectObject: orig_sound
    sound_start = Get start time
    sound_end = Get end time

    # 1. Filter out low-frequency rumble (< 80 Hz) and normalize intensity to 70 dB
    selectObject: orig_sound
    filtered_sound = Filter (pass Hann band): 80, 10000, 100
    Scale intensity: 70

    # 2. Detect silences on the normalized, filtered audio
    selectObject: filtered_sound
    raw_tg = To TextGrid (silences): minimum_pitch, time_step, silence_threshold, min_silent_duration, min_sounding_duration, "silent", "sounding"

    # 3. Collect and merge padded speech intervals
    selectObject: raw_tg
    n_orig = Get number of intervals: 1
    num_segs = 0

    for k from 1 to n_orig
        selectObject: raw_tg
        lbl$ = Get label of interval: 1, k
        if lbl$ == "sounding"
            t1 = Get start time of interval: 1, k
            t2 = Get end time of interval: 1, k

            p1 = max(sound_start, t1 - pad_seconds)
            p2 = min(sound_end, t2 + pad_seconds)

            # Merge with previous segment if padding causes an overlap
            if num_segs > 0 and p1 <= seg_end[num_segs]
                if p2 > seg_end[num_segs]
                    seg_end[num_segs] = p2
                endif
            else
                num_segs = num_segs + 1
                seg_start[num_segs] = p1
                seg_end[num_segs] = p2
            endif
        endif
    endfor

    # 4. Build clean final TextGrid with padded boundaries
    selectObject: orig_sound
    final_tg = To TextGrid: "speech", ""

    for s from 1 to num_segs
        selectObject: final_tg
        if seg_start[s] > sound_start
            nocheck Insert boundary: 1, seg_start[s]
        endif
        if seg_end[s] < sound_end
            nocheck Insert boundary: 1, seg_end[s]
        endif
    endfor

    # 5. Label padded speech intervals and silence intervals
    selectObject: final_tg
    n_final = Get number of intervals: 1
    for k from 1 to n_final
        selectObject: final_tg
        t_start = Get start time of interval: 1, k
        t_end = Get end time of interval: 1, k
        mid = (t_start + t_end) / 2
        is_speech = 0
        for s from 1 to num_segs
            if mid >= seg_start[s] and mid <= seg_end[s]
                is_speech = 1
            endif
        endfor

        if is_speech == 1
            Set interval text: 1, k, speech_label$
        else
            Set interval text: 1, k, silence_label$
        endif
    endfor

    # 6. Save TextGrid and clean up all objects
    selectObject: final_tg
    Save as text file: directory$ + soundname$ + ".TextGrid"

    removeObject: orig_sound, filtered_sound, raw_tg, final_tg
    appendInfoLine: "Created TextGrid for: ", filename$
endfor

removeObject: fileListObj