
# the cop and key point all are get correctly 
# the multiple cop of individual to plot in seperate board  and gcop is plot 

from Graph_window_main import*
from loading_process_widget import*
from board_update_plot_graph import*


class BOSEstimator(): 
    def __init__(self,frame ):
        self.frame=frame
        self.mobbo = MobboData()
        self.board_pose = board_pose_estimator()
        self.foot_detection_model=foot_detector()  
        self.recorder = FootDataRecorder()
        self.board_1_points_3d = None  
        self.board_2_points_3d = None  
        self.board_point_lock=threading.Lock()
        self.other_translation = None  # translation of the other board
        self.sother_rotation_matrix = None  # rotation matrix of the other board
        self.weight_1=None
        self.weight_2=None
        self.camera_widget = None  # Initialize camera_widget as None    
        self.Cop_thread=None
        self.bos_thread=None
        self.aruco_thread_=None
        self.bos_thread_running=False 
        self.Cop_thread_running=True
        self.aruco_thread_running=True   
        self.left_foot_polygon_point=None 
        self.right_foot_polygon_point=None
        self.foot_numpy_points=None
        self.foot_scatter_points=None

        self.board_point_lock =threading.Lock()
        self.data_lock = threading.Lock()
        self.board_points_3d = {}
        self.board_translations = {}
        self.board_rotations = {}
        self.board_ip = {}
        self.relative_translations = {}
        self.relative_rotations = {}
        self.ip_addresses = []
        self.reference_board_ip = None

        self.all_cops=[]
        self.all_weights=[]
        self.weight=0
        self.counter=0

        self.board_position_data=None


    def stop_all_threads(self):
         
         global stop_flag_aruco ,stop_threads,process_complete
         stop_flag_aruco = False   
         stop_threads=False
         process_complete=False
         with data_lock:
            varboard[0]=[""]
            referenceboard[0]=[" "]
         self.foot_detection_model.foot_prediction_stopthread()
         if self.bos_thread_running and  self.bos_thread is not None:
            #  print("compute bos is join")
             self.bos_thread.join()
             self.bos_thread_running=False

    

    def reset_all_threads(self):
        """Restart BOS processing without stopping all threads."""
        # print("Restarting process...")

        self.button=ResetButtonProcess()
        # Start a new worker thread without quitting or closing existing threads
        self.button.start_worker_thread(self.frame,bos_estimator)



 
         

    def thread_process_all(self,frame):
        global process_complete

        if not self.bos_thread_running :
            self.bos_thread = threading.Thread(target=bos_estimator.compute_BOS)
            self.bos_thread.start()
            self.bos_thread_running=True
            # print("bos_thread is running")

        self.aruco_thread_ = threading.Thread(target=bos_estimator.run_aruco, args=(visualizer,1280, 720, MAT, DIST,frame))
        self.aruco_thread_.start()
        end_time=time.time

        process_complete=True
        # print("keypoint thread is run")
    
 

    def board_pose_detected_set(self, frame):
        
        frame1 = frame
        board_pose_data = self.board_pose.board_pose(frame1)
        self.board_position_data=board_pose_data
        self.mobbo.set_board_data(self.board_position_data)
        print(board_pose_data)
        time.sleep(0.5)

        self.board_points_3d = {}
        self.board_translations = {}
        self.board_rotations = {}
        self.board_ip = {}
        self.relative_translations = {}
        self.relative_rotations = {}
        self.ip_addresses = []
        self.reference_board_ip = None
        self.reference_board_id=None

        translations = []
        rotation_matrices = []
        ip_addresses = []
        ids = []
        self.board_points_3d = {}

        for i in range(len(board_pose_data)):
            translation = board_pose_data[i][0]['board_translation'].reshape(3, 1)
            rotation_matrix = board_pose_data[i][0]['rotation_matrix'].reshape(3, 3)
            board_address = board_pose_data[i][0]['ip_address']
            boards_ids = board_pose_data[i][0]['board_aruco_ids'].flatten().tolist()
            ids.extend(boards_ids)
            translations.append(translation)
            rotation_matrices.append(rotation_matrix)
            ip_addresses.append(board_address)

            time.sleep(1)

        distances = [t[2, 0] for t in translations]
        ref_index = np.argmin(distances)  # Closest board as reference
        self.reference_board_ip = ip_addresses[ref_index]
        self.reference_board_id=ids[ref_index]

        with self.board_point_lock:
            self.board_points_3d.clear()
            
            self.board_translations.clear()
            self.board_rotations.clear()
            self.relative_translations.clear()
            self.relative_rotations.clear()
            self.reference_board_translation=None
            self.reference_board_rotation=None

            for i in range(len(translations)):
                board_ids = ids[i]
                self.board_ip[board_ids] = ip_addresses[i]
                self.board_translations[board_ids] = translations[i]
                self.board_rotations[board_ids] = rotation_matrices[i]

                board_points_3d, _ = get_rectangle_corners_3d(
                    translations[i], cv2.Rodrigues(rotation_matrices[i])[0], mat, dist, 0.6, 0.45
                )

                board_position_find_realtime = plot_rectangle_3d_points(translations[ref_index], cv2.Rodrigues(rotation_matrices[ref_index])[0],
                                                                        translations[ref_index], cv2.Rodrigues(rotation_matrices[ref_index])[0], board_points_3d)
                self.board_points_3d[board_ids] = board_position_find_realtime

                if i != ref_index:
                    relative_rotation = np.matmul(
                        np.transpose(rotation_matrices[ref_index]), rotation_matrices[i]
                    )
                    relative_translation = np.matmul(
                        np.transpose(rotation_matrices[ref_index]),
                        (translations[i] - translations[ref_index])
                    )
                    self.relative_rotations[board_ids] = relative_rotation
                    self.relative_translations[board_ids] = relative_translation
            

            self.reference_board_translation=translations[ref_index]
            self.reference_board_rotation=cv2.Rodrigues(rotation_matrices[ref_index])[0]

            if self.counter==0:
                self.board_pose_mesh_update_graph=BoardMeshPlotter(visualizer.view)
                self.counter+=1
            self.board_pose_mesh_update_graph.update_boards(self.board_points_3d,self.reference_board_id)

        global stop_flag_aruco, stop_threads
        stop_flag_aruco = True
        stop_threads = True
        
        self.thread_process_all(frame1)


    

    def compute_BOS(self):
        global stop_flag_aruco, stop_threads

        while stop_threads and stop_flag_aruco:
            if self.mobbo.cop_data:
                addr_keys = list(self.mobbo.cop_data.keys())

                if len(addr_keys) >= 2:
                    total_weighted_cop = np.zeros((3, 1))
                    total_weight = 0
                    self.all_cops  = []   

                    cop1_transformed = None   
                    cop2_transformed = None   
                    weight_1 = None
                    weight_2 = None
                     

                    # Iterate through all available CoPs
                    for addr in addr_keys:
                        copx, copy, w = self.mobbo.cop_data[addr]
                        weight=w
                        cop = np.array([copx, copy, 0]).reshape(3, 1)

                        # Apply 180-degree rotation
                        rotation_180_n = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
                        cop_transformed = np.matmul(rotation_180_n.T, cop) / 100  

                        board_ip = str(addr[0]).strip().lower()
                        self.reference_board_ip = str(self.reference_board_ip).strip().lower()

                         

                        if board_ip == self.reference_board_ip:  
                            # This is the reference board → store its transformed CoP
                            
                            cop1_transformed = cop_transformed
                            weight_1 = w
                            self.all_cops .append((cop1_transformed, w))
                             
                            

                        else:  
                            # This is NOT the reference board → Apply additional transformations if available
                            
                            board_id_get = next((k for k, v in self.board_ip.items() if str(v).strip().lower()== board_ip), None)

                             
                            cop_transformed = np.matmul(self.relative_rotations[board_id_get], cop_transformed)
                            cop_transformed += self.relative_translations[board_id_get]

                            self.all_cops.append((cop_transformed, w))  
                            reference_found = False

                        # Compute total weighted CoP
                        total_weighted_cop += w * cop_transformed
                        total_weight += w

                    # Sort non-reference CoPs by weight (descending order)
                    self.all_cops.sort(key=lambda x: x[1], reverse=True)
                    self.weight=total_weight
                    
                    
                    
                    self.weight_1 = weight_1
                    self.weight_2 = weight_2

                    # Compute final global CoP
                    Gcop = total_weighted_cop / total_weight if total_weight != 0 else np.zeros((3, 1))
                    visualizer.cop_and_gcop_update(self.all_cops,total_weight)
                    # # Update shared data under lock
                    with data_lock:
                         
                        if gcop1 is not None:
                            gcop1[:] = Gcop.flatten()


                     

            time.sleep(0.01)

        # print("compute_BOS thread has exited")
        self.bos_thread_running = False


    def foot_shape_get_numpy_and_scatter_points(self,foot_keys,right_heel,right_toe,left_heel,left_toe):
            
            
            self.left_foot_polygon_point=None
            self.right_foot_polygon_point=None

            
            self.foot_numpy_points = [None, None]
            self.foot_scatter_points = [None, None]

            if foot_keys:
                # print("the foot graph method is access")
                from matplotlib.path import Path
                
                 
                if not np.isnan(right_heel).any() and not np.isnan(right_toe).any():
                    # print("the right inside")
                    self.right_foot_polygon_point, right_foot = create_foot_polygon_3d(
                        right_toe, right_heel, 0.27, 0.07, 0.1, 0.020, is_left=False
                    )
                    right = True
                    self.foot_numpy_points[0] = right_foot
                    self.foot_scatter_points[0] = [right_heel, right_toe]
                if not np.isnan(left_heel).any() and not np.isnan(left_toe).any():
                    # print("the left inside")
                    self.left_foot_polygon_point, left_foot = create_foot_polygon_3d(
                        left_toe, left_heel, 0.27, 0.07, 0.1, 0.020, is_left=True
                    )
                    left = True
                    self.foot_numpy_points[1] = left_foot
                    self.foot_scatter_points[1] = [left_heel, left_toe]

                
                self.mobbo.set_foot_points(
                     self.foot_numpy_points[1],
                     self.foot_numpy_points[0]
                )

                                
                


    

        

           

    def run_aruco(self,visualizer, w, h, mat, dist,frame):

        """
        Function to process ArUco markers and use the data from compute_BOS.
        """
        frame2=frame
        
        ref_rotation_matrix =  self.reference_board_rotation
        ref_translation = self.reference_board_translation

        # print("refence id: ", self.reference_board_id,  "ref_rotation_matrix:",  ref_rotation_matrix  ,  "ref_translation" , ref_translation,  "full_relativerotation :"  , self.board_rotations)


        self.foot_detection_model.start_detection(frame2)
        global stop_flag_aruco ,stop_threads
        while     stop_threads and  stop_flag_aruco:
            left_heel_vector_ = np.full_like(left_heel_vector, np.nan)
            left_toe_vector_ = np.full_like(left_toe_vector, np.nan)
            right_heel_vector_ = np.full_like(right_heel_vector, np.nan)
            right_toe_vector_ = np.full_like(right_toe_vector, np.nan)
             
            foot_keys, depth_frame1, image1 = self.foot_detection_model.get_keypoints()
            # foot_keys, _, _ = self.foot_detection_model.get_keypoints()
            # image1,depth_frame1=frame2.get_Frames()
            # foot_keys,_,_ = self.foot_detection_model.get_keypoints()
            if foot_keys is not None:

                # print("the foot keys is fetch")
                def get_3d_point(key):
                    return (
                        get_any_3d_points(foot_keys[key][0], foot_keys[key][1], depth_frame1, MAT)
                        if key in foot_keys
                        else None
                    )
                right_top_3d = get_3d_point('right_top')
                right_bottom_3d = get_3d_point('right_bottom')
                left_top_3d = get_3d_point('left_top')
                left_bottom_3d = get_3d_point('left_bottom')   
                 

                with self.board_point_lock:
                    # Get all available board IDs dynamically
                    board_data = self.board_points_3d  # Dictionary containing board IDs as keys and board data as values

                    if not board_data:
                        print("Error: No board points data available!")
                    else:
                        
                        # gcop_weight=self.weight
                        foot_start= True

                        if foot_start:
                            if left_top_3d is not None and left_bottom_3d is not None:
                                if np.any(left_top_3d) and np.any(left_bottom_3d):  # Ensure arrays have valid data
                                    left_heel_vector_ = return_BOS_vectors_singlekeypoint_pyqt(
                                        ref_translation, ref_rotation_matrix, ref_translation, ref_rotation_matrix, left_top_3d 
                                    )
                                    left_toe_vector_ = return_BOS_vectors_singlekeypoint_pyqt(
                                        ref_translation, ref_rotation_matrix, ref_translation, ref_rotation_matrix, left_bottom_3d 
                                    )

                        if foot_start:
                            if right_top_3d is not None and right_bottom_3d is not None:
                                if np.any(right_top_3d) and np.any(right_bottom_3d):  # Ensure arrays have valid data
                                    right_heel_vector_ = return_BOS_vectors_singlekeypoint_pyqt(
                                        ref_translation, ref_rotation_matrix, ref_translation, ref_rotation_matrix, right_top_3d 
                                    )
                                    right_toe_vector_ = return_BOS_vectors_singlekeypoint_pyqt(
                                        ref_translation, ref_rotation_matrix, ref_translation, ref_rotation_matrix, right_bottom_3d
                                    )
 

            self.foot_shape_get_numpy_and_scatter_points(foot_keys,right_heel_vector_,right_toe_vector_,left_heel_vector_,left_toe_vector_)

            # human keypoints
            key_bool=True
            try:
                if  key_bool :
                    # processed_frame = image.copy()
                    processed_frame = image1
                    
                    results = pose.process(cv2.cvtColor(processed_frame , cv2.COLOR_BGR2RGB))
                    if results.pose_landmarks:
                        

                        if results.pose_landmarks is None:
                            print("No pose detected!")
                            continue
                        keypoints_3d_dict = get_keypoints_3d_sealibrary(results.pose_landmarks.landmark, depth_frame1, mat)
                        keypoints_matrix = np.array([keypoints_3d_dict[k] if keypoints_3d_dict[k] is not None else [None, None, None] for k in keypoints_3d_dict.keys()])
                        corrected_keypoints = update_buffer(keypoints_matrix)

                        # print("ref roatation :",ref_rotation_matrix  , "ref translation: "  , ref_translation ,  "corrected keypoints:  ", corrected_keypoints )
                        
                        keypoints_from_ref_board = return_BOS_vectors_singlekeypoint(ref_translation, ref_rotation_matrix,
                                        ref_translation, ref_rotation_matrix, corrected_keypoints)
                        
                        # print("the human keypoits starting")
                        with data_lock:
                            pose_3d_keypoints[:] = keypoints_from_ref_board

                        # print("keypoint",  keypoints_from_ref_board)
                        keypoint_angle=get_all_angles_from_18x3(keypoints_matrix)
                        keypoint_angle=np.array(keypoint_angle). reshape((8,1))
                        with data_lock:
                            angles[:]=keypoint_angle
                        desired_keypoints = ['head', 'neck', 'right_shoulder', 'left_shoulder',  'right_elbow', 'left_elbow', 'right_hand', 'left_hand', 'right_hip', 'left_hip',
                            'right_knee', 'left_knee', 'right_foot', 'left_foot','left_heel','right_heel','left_foot_index','right_foot_index']
                        if results.pose_landmarks:
                            for key in desired_keypoints:
                                landmark_index = keypoints[key]
                                landmark = results.pose_landmarks.landmark[landmark_index]
                                cx = int(landmark.x * image1.shape[1])
                                cy = int(landmark.y * image1.shape[0])
                                cv2.circle(image1, (cx, cy), 2, (0, 255, 0), cv2.FILLED)
                    
                    else:
                         
                        keypoints_from_ref_board = np.full((18, 3), np.nan)  # Set all keypoints to NaN

                        with data_lock:
                            pose_3d_keypoints[:] = keypoints_from_ref_board
                    # print("the image condition is before is work")
                     
                     
                    if image1 is not None:
                        # visualizer.latest_frame = image1
                        # cv2.imshow(image1)
                        # print("the image is visualizer to update")
                        visualizer.camera_update(image1)
                
 
      

                else:
                    time.sleep(0.1)
            except Exception as e:
                pass

            
         
        
  
 

  

 

 


def show_error_message(error_message):
    """Display an error message in a QMessageBox."""
    error_dialog = QtWidgets.QMessageBox()
    error_dialog.setIcon(QtWidgets.QMessageBox.Critical)
    error_dialog.setWindowTitle("Error")
    error_dialog.setText("An error occurred:")
    error_dialog.setInformativeText(error_message)
    error_dialog.setStandardButtons(QtWidgets.QMessageBox.Ok)
    error_dialog.setText("Restart Application")
    error_dialog.exec_()


if __name__ == "__main__":
    from Frame_Process import *

    app = QtWidgets.QApplication([])
     

    # Create and show the loading window
    loading_window = LoadingWindow()
    loading_window.show()

    # Initialize frame processing and BOS estimator
    frame = Frame_Process()
    bos_estimator = BOSEstimator(frame)
    visualizer = ArUco3DVisualizer(bos_estimator)

    

    # Create a thread and worker for BOS processing
    thread = QtCore.QThread()
    worker = BOSWorker(frame, bos_estimator)
    worker.moveToThread(thread)

    # Connect signals
    worker.finished.connect(lambda: (
        loading_window.close(),  # Close loading window
        visualizer.show()       # Show the visualizer
    ))
    worker.error.connect(show_error_message)  # Display errors in a message box
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    worker.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)

    # Start the worker thread
    thread.start()

    # # Exit application gracefully
    try:
        sys.exit(app.exec_())
    except SystemExit:
        bos_estimator.stop_all_threads()
        frame.stop()
        print("Application exited and all threads stopped.")

