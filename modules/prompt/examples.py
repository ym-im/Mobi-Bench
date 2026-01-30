"""Few-shot and scenario examples for prompts."""

FEW_SHOT_ACTION_EXAMPLE = """
Here is a reference example showing how you should reason about one step and respond in JSON format. Review it to remind yourself of your role, then focus on the current screen and decide what to do next.
Example:
<screen>
<div bounds="[0,128][1080,2337]" index="0">
  <Button bounds="[0,128][1080,2337]" index="1" />
  <Button bounds="[0,128][1080,275]" index="2">
    <Button description="Show navigation drawer" bounds="[0,128][147,275]" index="3" />
  </Button>

  <ScrollView description="Home timeline list" scrollable="true" bounds="[0,275][1080,2337]" index="4">

    <Button long-clickable="true" bounds="[0,275][1080,1642]" index="5">
      <div description="Sophia Lee @SophiaLee989612.               2 minutes ago.     " bounds="[0,275][1080,1641]" index="6">
        <div bounds="[32,275][1080,1641]" index="7">
          <Button description="Profile image" bounds="[32,301][137,406]" index="8" />
          <div bounds="[163,280][1080,1641]" index="9">
            <Button bounds="[985,280][1069,364]" index="10" />
            <div bounds="[163,343][1048,1641]" index="11">
              <Button bounds="[163,361][1048,1536]" index="12">
                <Button description="Image" bounds="[163,361][1048,1536]" index="13" />
              </Button>
              <div bounds="[163,1536][1048][1641]" index="14">
                <Button bounds="[163,1536][338,1641]" index="15" />
                <Button bounds="[338,1536][539,1641]" index="16" />
                <Button bounds="[539,1536][740,1641]" index="17" />
                <Button bounds="[740,1536][941,1641]" index="18" />
                <Button bounds="[941,1536][1048,1641]" index="19" />
              </div>
            </div>
          </div>
        </div>
      </div>
    </Button>

    <Button long-clickable="true" bounds="[0,1642][1080,2337]" index="20">
      <div description="Sophia Lee @SophiaLee989612.               2 days ago.     15 verified views. " bounds="[0,1642][1080,2337]" index="21">
        <div bounds="[32,1642][1080,2337]" index="22">
          <Button description="Profile image" bounds="[32,1668][137,1773]" index="23" />
          <div bounds="[163,1647][1080,2337]" index="24">
            <Button bounds="[985,1647][1069,1731]" index="25" />
            <Button bounds="[163,1728][1048,2337]" index="26">
              <Button description="Image" bounds="[163,1728][1048,2337]" index="27" />
            </Button>
          </div>
        </div>
      </div>
    </Button>

  </ScrollView>

  <div bounds="[668,1611][1080,2190]" index="28">
    <div bounds="[668,1611][1080,2106]" index="29">
      <TextField bounds="[668,1635][902,1713]" index="30">Spaces</TextField>
      <Button description="Start your Space" bounds="[902,1611][1027,1736]" index="31" />
      <TextField bounds="[676,1760][902,1838]" index="32">Photos</TextField>
      <Button description="Post Photos" bounds="[902,1736][1027,1861]" index="33" />
      <TextField bounds="[770,1890][902,1957]" index="34">Gif</TextField>
      <Button description="Post Gif" bounds="[902,1861][1027,1986]" index="35" />
      <TextField bounds="[735,2039][902,2106]" index="36">Post</TextField>
    </div>
    <Button description="New post" long-clickable="true" bounds="[891,2001][1038,2148]" index="37" />
  </div>

  <div bounds="[0,2190][1080,2337]" index="38">
    <div description="Home. New items" bounds="[0,2190][216,2337]" index="39" />
    <Button description="Search and Explore" bounds="[216,2190][432,2337]" index="40" />
    <Button description="Communities" bounds="[432,2190][648,2337]" index="41" />
    <Button description="Notifications" bounds="[648,2190][864,2337]" index="42" />
    <Button description="Messages" bounds="[864,2190][1080,2337]" index="43" />
  </div>

</div>

</screen>
Goal: On Zoom, edit my scheduled meeting 'Weekly group meeting', turn 'Enable waiting room' on.
Correct Action: {{"action_type": "click", "index": 37}} or {{"action_type": "click", "index": 36}}
"""

SCENARIO_SHOT_ACTION_EXAMPLE = """
Scenario Example: Open Snapchat spotlight page and like the first video.
This walkthrough demonstrates an entire task from start to finish. Use it as inspiration and then carefully plan what to do on the current screen.

Step 1:
<screen>
UI element 0: {"index": 0, "bounds": "[99,159][1023,430]", "is_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
UI element 1: {"index": 1, "text": "Wed, Nov 12", "content_description": "Wed, Nov 12", "bounds": "[99,227][1023,289]", "is_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
UI element 2: {"index": 2, "content_description": "Home", "bounds": "[0,63][1080,2337]", "is_enabled": "True"}
UI element 3: {"index": 3, "text": "Phone", "content_description": "Phone", "bounds": "[76,1873][249,2068]", "is_clickable": "True", "is_long_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
UI element 4: {"index": 4, "text": "Messages", "content_description": "Messages", "bounds": "[328,1873][501,2068]", "is_clickable": "True", "is_long_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
UI element 5: {"index": 5, "text": "Chrome", "content_description": "Chrome", "bounds": "[580,1873][753,2068]", "is_clickable": "True", "is_long_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
UI element 6: {"index": 6, "text": "Settings", "content_description": "Settings", "bounds": "[832,1873][1004,2068]", "is_clickable": "True", "is_long_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
UI element 7: {"index": 7, "content_description": "Search", "bounds": "[75,2125][1004,2290]", "is_clickable": "True", "is_long_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
</screen>
Action: {{"action_type": "open_app", "params": {{"app": "Snapchat"}}}}
Description: Open Snapchat app.

Step 2:
<screen>
UI element 21: {"index": 21, "content_description": "Spotlight", "bounds": "[838,2132][1079,2263]", "is_clickable": "True", "is_long_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
UI element 22: {"index": 22, "content_description": "Spotlight", "bounds": "[896,2134][980,2218]", "is_enabled": "True"}
UI element 23: {"index": 23, "text": "Spotlight", "bounds": "[872,2218][1003,2261]", "is_enabled": "True"}
</screen>
Action: {{"action_type": "click", "index": 21}}
Description: Click on Spotlight tab.

Step 3:
<screen>
UI element 7: {"index": 7, "bounds": "[938,1450][1069,1609]", "is_clickable": "True", "is_focusable": "True", "is_enabled": "True"}
</screen>
Action: {{"action_type": "click", "index": 7}}
Description: Click on like button for the first video.

Step 4:
Action: {{"action_type": "finish", "status": "complete"}}
Description: Task completed - liked the first video on Spotlight.
"""
