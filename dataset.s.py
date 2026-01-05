import os
import os.path as osp
import glob
import json
import torch
import numpy as np
import trimesh
from torch_geometric.data import Dataset, Data
from torch_geometric.utils import to_undirected
from plyfile import PlyData


def mesh_to_edge_index(mesh):
    """
    Extract edge_index from trimesh object
    Args:
        mesh: trimesh.Trimesh object
    Returns:
        edge_index: [2, E] tensor of edges
    """
    edges = mesh.edges_unique
    edge_index = torch.tensor(edges.T, dtype=torch.long)
    # Make undirected
    edge_index = to_undirected(edge_index)
    return edge_index


def sample_points_from_mesh(mesh, num_points, use_normals=True):
    """
    Sample point cloud from mesh surface
    Args:
        mesh: trimesh.Trimesh object
        num_points: number of points to sample
        use_normals: whether to compute normals
    Returns:
        points: [N, 3] coordinates
        normals: [N, 3] normals (if use_normals=True)
        face_indices: [N] which face each point came from
    """
    # Sample evenly from mesh faces
    points, face_indices = trimesh.sample.sample_surface_even(mesh, num_points)
    
    if use_normals:
        # Get face normals for sampled points
        face_normals = mesh.face_normals[face_indices]
        return points, face_normals, face_indices
    
    return points, face_indices


class BuildingNet(Dataset):
    """
    BuildingNet Dataset Loader
    - Supports point cloud input with GT mesh
    - Automatically generates point cloud if not available
    - Returns both input point cloud and GT mesh for watermarking
    """
    def __init__(self, root, split='train', num_points=2048, use_mesh_gt=True,
                 normalize=True, transform=None, pre_transform=None):
        """
        Args:
            root: dataset root directory
            split: 'train', 'val', or 'test'
            num_points: number of points to sample if no point cloud exists
            use_mesh_gt: if True, load mesh as ground truth
            normalize: if True, normalize to unit sphere
        """
        self.split = split
        self.num_points = num_points
        self.use_mesh_gt = use_mesh_gt
        self.normalize = normalize
        super().__init__(root, transform, pre_transform)
        
        # Load the split names (train_split.txt, etc.)
        split_file = osp.join(self.raw_dir, 'splits', f'{split}_split.txt')
        if osp.exists(split_file):
            with open(split_file, 'r') as f:
                self.model_names = [line.strip() for line in f]
        else:
            # Fallback: scan all available models
            print(f"Warning: {split_file} not found. Scanning directory...")
            ply_files = glob.glob(osp.join(self.raw_dir, 'POINT_CLOUDS', '*.ply'))
            self.model_names = [osp.splitext(osp.basename(f))[0] for f in ply_files]

    @property
    def raw_file_names(self):
        return ['POINT_CLOUDS', 'OBJ_MODELS', 'BuildingNet_dataset_v1']

    @property
    def processed_file_names(self):
        return [f'{name}.pt' for name in self.model_names]

    def process(self):
        for name in self.model_names:
            try:
                # Path setup
                ply_path = osp.join(self.raw_dir, 'POINT_CLOUDS', f'{name}.ply')
                obj_path = osp.join(self.raw_dir, 'OBJ_MODELS', f'{name}.obj')
                label_path = osp.join(self.raw_dir, 'model_data', 'point_cloud', 
                                     'point_labels', f'{name}.json')
                
                # Initialize variables
                input_pos = None
                input_x = None
                mesh_pos = None
                mesh_faces = None
                mesh_edge_index = None
                
                # 1. Try to load point cloud (if exists)
                has_pointcloud = osp.exists(ply_path)
                
                if has_pointcloud:
                    # Load PLY point cloud
                    plydata = PlyData.read(ply_path)
                    v = plydata['vertex']
                    input_pos = np.stack([v['x'], v['y'], v['z']], axis=1)
                    
                    # Extract normals and RGB if available
                    features = []
                    if 'nx' in v.data.dtype.names:
                        norm = np.stack([v['nx'], v['ny'], v['nz']], axis=1)
                        features.append(norm)
                    if 'red' in v.data.dtype.names:
                        rgb = np.stack([v['red'], v['green'], v['blue']], axis=1) / 255.0
                        features.append(rgb)
                    
                    if features:
                        input_x = np.concatenate(features, axis=1)
                    
                    input_pos = torch.tensor(input_pos, dtype=torch.float)
                    if input_x is not None:
                        input_x = torch.tensor(input_x, dtype=torch.float)
                
                # 2. Load GT mesh (if requested and exists)
                if self.use_mesh_gt and osp.exists(obj_path):
                    mesh = trimesh.load(obj_path, force='mesh', process=False)
                    
                    # Normalize mesh if requested
                    if self.normalize:
                        mesh.vertices -= mesh.vertices.mean(axis=0)
                        max_dist = np.max(np.linalg.norm(mesh.vertices, axis=1))
                        if max_dist > 0:
                            mesh.vertices /= max_dist
                    
                    # Store mesh data
                    mesh_pos = torch.tensor(mesh.vertices, dtype=torch.float)
                    mesh_faces = torch.tensor(mesh.faces, dtype=torch.long)
                    mesh_edge_index = mesh_to_edge_index(mesh)
                    
                    # If no point cloud, sample from mesh
                    if not has_pointcloud:
                        points, normals, _ = sample_points_from_mesh(
                            mesh, self.num_points, use_normals=True
                        )
                        input_pos = torch.tensor(points, dtype=torch.float)
                        input_x = torch.tensor(normals, dtype=torch.float)
                
                # 3. Load semantic labels (if available)
                y = None
                if osp.exists(label_path) and input_pos is not None:
                    y = torch.zeros(input_pos.size(0), dtype=torch.long)
                    with open(label_path, 'r') as f:
                        labels_dict = json.load(f)
                        for pt_idx, label_id in labels_dict.items():
                            idx = int(pt_idx)
                            if idx < y.size(0):
                                y[idx] = int(label_id)
                
                # 4. Create Data object
                data = Data(
                    # Input point cloud
                    x=input_x,           # [N_in, C] features (normals, rgb)
                    pos=input_pos,       # [N_in, 3] input points
                    y=y,                 # [N_in] semantic labels
                    
                    # GT mesh (for loss calculation)
                    mesh_pos=mesh_pos,           # [N_mesh, 3] mesh vertices
                    mesh_faces=mesh_faces,       # [F, 3] mesh faces
                    mesh_edge_index=mesh_edge_index,  # [2, E] mesh edges
                    
                    # Metadata
                    model_name=name,
                    has_pointcloud=has_pointcloud
                )
                
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                
                torch.save(data, osp.join(self.processed_dir, f'{name}.pt'))
                
            except Exception as e:
                print(f"Error processing {name}: {e}")
                continue

    def len(self):
        return len(self.model_names)

    def get(self, idx):
        data = torch.load(osp.join(self.processed_dir, f'{self.model_names[idx]}.pt'))
        if self.transform is not None:
            data = self.transform(data)
        return data


class ShapeNet(Dataset):
    """
    ShapeNet Dataset Loader
    - Samples point cloud from mesh
    - Returns both input point cloud and GT mesh
    - Supports ShapeNetCore v1/v2 structure
    """
    def __init__(self, root, categories=None, split='train', num_points=2048,
                 normalize=True, use_normals=True, transform=None, pre_transform=None):
        """
        Args:
            root: dataset root directory (e.g., './data/ShapeNetCore.v2')
            categories: list of synset IDs or None for all (e.g., ['02691156', '02958343'])
            split: 'train', 'val', or 'test'
            num_points: number of points to sample from mesh
            normalize: if True, normalize to unit sphere
            use_normals: if True, compute surface normals
        """
        self.split = split
        self.num_points = num_points
        self.normalize_mesh = normalize
        self.use_normals = use_normals
        self.categories = categories
        self.synset_to_category = self._load_category_mapping()
        super().__init__(root, transform, pre_transform)

    def _load_category_mapping(self):
        """Load ShapeNet taxonomy (synset ID to category name)"""
        # Common ShapeNet categories
        mapping = {
            '02691156': 'airplane', '03790512': 'motorcycle', '04468005': 'train', '02958343': 'car',
           # '02773838': 'bag', '02801938': 'basket',
           # '02808440': 'bathtub', '02818832': 'bed', '02828884': 'bench',
           # '02876657': 'bottle', '02880940': 'bowl', '02924116': 'bus',
           # '02933112': 'cabinet', '02942699': 'camera', 
           # '03001627': 'chair', '03046257': 'clock', '03085013': 'keyboard',
           # '03207941': 'dishwasher', '03211117': 'display', '03261776': 'earphone',
           # '03325088': 'faucet', '03337140': 'file', '03467517': 'guitar',
           # '03513137': 'helmet', '03593526': 'jar', '03624134': 'knife',
           # '03636649': 'lamp', '03642806': 'laptop', '03691459': 'loudspeaker',
           # '03710193': 'mailbox', '03759954': 'microphone', '03761084': 'microwave',
           #  '03797390': 'mug', '03928116': 'piano',
           # '03938244': 'pillow', '03948459': 'pistol', '03991062': 'pot',
           # '04004475': 'printer', '04074963': 'remote_control', '04090263': 'rifle',
           # '04099429': 'rocket', '04225987': 'skateboard', '04256520': 'sofa',
           # '04330267': 'stove', '04379243': 'table', '04401088': 'telephone',
           # '04460130': 'tower',  '04530566': 'watercraft',
           # '04554684': 'washer',
        }
        return mapping

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [f'{self.split}_file_list.pt']

    def process(self):
        # Scan ShapeNet directory structure
        print(f"Scanning {self.raw_dir} for ShapeNet models...")
        
        # Get all synset directories
        if self.categories is not None:
            synset_dirs = [osp.join(self.raw_dir, cat) for cat in self.categories 
                          if osp.isdir(osp.join(self.raw_dir, cat))]
        else:
            synset_dirs = [osp.join(self.raw_dir, d) for d in os.listdir(self.raw_dir)
                          if osp.isdir(osp.join(self.raw_dir, d))]
        
        file_list = []
        for synset_dir in synset_dirs:
            synset_id = osp.basename(synset_dir)
            
            # Check for split file
            split_file = osp.join(synset_dir, f'{self.split}.txt')
            if osp.exists(split_file):
                # Use official split
                with open(split_file, 'r') as f:
                    model_ids = [line.strip() for line in f]
            else:
                # Use all models in directory
                model_ids = [d for d in os.listdir(synset_dir) 
                           if osp.isdir(osp.join(synset_dir, d))]
            
            # Find mesh files for each model
            for model_id in model_ids:
                model_dir = osp.join(synset_dir, model_id, 'models')
                
                # Try different file names (v1 vs v2 structure)
                mesh_candidates = [
                    osp.join(model_dir, 'model_normalized.obj'),
                    osp.join(model_dir, 'model.obj'),
                    osp.join(synset_dir, model_id, 'model.obj'),
                ]
                
                mesh_path = None
                for candidate in mesh_candidates:
                    if osp.exists(candidate):
                        mesh_path = candidate
                        break
                
                if mesh_path:
                    file_list.append({
                        'mesh_path': mesh_path,
                        'synset_id': synset_id,
                        'model_id': model_id,
                        'category': self.synset_to_category.get(synset_id, 'unknown')
                    })
        
        print(f"Found {len(file_list)} models for split '{self.split}'")
        torch.save(file_list, self.processed_paths[0])

    def __len__(self):
        if not hasattr(self, 'file_list') or not self.file_list:
            self.file_list = torch.load(self.processed_paths[0])
        return len(self.file_list)

    def get(self, idx):
        if not hasattr(self, 'file_list') or not self.file_list:
            self.file_list = torch.load(self.processed_paths[0])
        
        item = self.file_list[idx]
        mesh_path = item['mesh_path']
        
        try:
            # 1. Load mesh
            mesh = trimesh.load(mesh_path, force='mesh', process=False)
            
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
                raise ValueError("Invalid or empty mesh")
            
            # 2. Normalize
            if self.normalize_mesh:
                mesh.vertices -= mesh.vertices.mean(axis=0)
                max_dist = np.max(np.linalg.norm(mesh.vertices, axis=1))
                if max_dist > 0:
                    mesh.vertices /= max_dist
            
            # 3. Sample point cloud from mesh surface
            if self.use_normals:
                points, normals, _ = sample_points_from_mesh(
                    mesh, self.num_points, use_normals=True
                )
                input_x = torch.tensor(normals, dtype=torch.float)
            else:
                points, _ = sample_points_from_mesh(
                    mesh, self.num_points, use_normals=False
                )
                input_x = None
            
            input_pos = torch.tensor(points, dtype=torch.float)
            
            # 4. Store GT mesh data
            mesh_pos = torch.tensor(mesh.vertices, dtype=torch.float)
            mesh_faces = torch.tensor(mesh.faces, dtype=torch.long)
            mesh_edge_index = mesh_to_edge_index(mesh)
            
            # 5. Create Data object
            data = Data(
                # Input point cloud
                x=input_x,           # [N_in, 3] normals
                pos=input_pos,       # [N_in, 3] sampled points
                
                # GT mesh
                mesh_pos=mesh_pos,           # [N_mesh, 3] mesh vertices
                mesh_faces=mesh_faces,       # [F, 3] mesh faces
                mesh_edge_index=mesh_edge_index,  # [2, E] mesh edges
                
                # Metadata
                synset_id=item['synset_id'],
                model_id=item['model_id'],
                category=item['category'],
                has_pointcloud=False  # Always sampled from mesh
            )
            
            if self.transform is not None:
                data = self.transform(data)
            
            return data
            
        except Exception as e:
            print(f"Error loading {mesh_path}: {e}")
            # Return dummy data
            dummy_pos = torch.zeros((self.num_points, 3), dtype=torch.float)
            dummy_x = torch.zeros((self.num_points, 3), dtype=torch.float) if self.use_normals else None
            
            return Data(
                x=dummy_x,
                pos=dummy_pos,
                mesh_pos=dummy_pos.clone(),
                mesh_faces=torch.zeros((1, 3), dtype=torch.long),
                mesh_edge_index=torch.zeros((2, 0), dtype=torch.long),
                synset_id=item['synset_id'],
                model_id=item['model_id'],
                category='invalid',
                has_pointcloud=False
            )


class Objaverse(Dataset):
    """
    Objaverse Dataset Loader
    - Automatically generates point cloud from mesh
    - Returns both input point cloud and GT mesh
    - Handles large-scale diverse 3D assets
    """
    def __init__(self, root, num_points=2048, normalize=True, 
                 use_normals=True, transform=None, pre_transform=None):
        """
        Args:
            root: dataset root directory
            num_points: number of points to sample from mesh
            normalize: if True, normalize to unit sphere
            use_normals: if True, compute surface normals
        """
        self.num_points = num_points
        self.normalize_mesh = normalize
        self.use_normals = use_normals
        self.file_list = []
        super().__init__(root, transform, pre_transform)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['file_list.pt']

    def download(self):
        pass

    def process(self):
        # Scan directory for 3D mesh files
        print(f"Scanning {self.raw_dir} for mesh files...")
        extensions = ['*.glb', '*.gltf', '*.obj', '*.ply', '*.stl']
        files = []
        for ext in extensions:
            files.extend(glob.glob(osp.join(self.raw_dir, "**", ext), recursive=True))
        
        print(f"Found {len(files)} mesh files. Saving file list...")
        torch.save(files, self.processed_paths[0])

    def __len__(self):
        if not self.file_list:
            self.file_list = torch.load(self.processed_paths[0])
        return len(self.file_list)

    def get(self, idx):
        if not self.file_list:
            self.file_list = torch.load(self.processed_paths[0])
            
        mesh_path = self.file_list[idx]
        
        try:
            # 1. Load mesh
            mesh = trimesh.load(mesh_path, force='mesh', process=False)
            
            # Handle empty or invalid meshes
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
                raise ValueError("Invalid or empty mesh")
            
            # 2. Normalize
            if self.normalize_mesh:
                mesh.vertices -= mesh.vertices.mean(axis=0)
                max_dist = np.max(np.linalg.norm(mesh.vertices, axis=1))
                if max_dist > 0:
                    mesh.vertices /= max_dist
            
            # 3. Sample point cloud from mesh surface
            if self.use_normals:
                points, normals, _ = sample_points_from_mesh(
                    mesh, self.num_points, use_normals=True
                )
                input_x = torch.tensor(normals, dtype=torch.float)
            else:
                points, _ = sample_points_from_mesh(
                    mesh, self.num_points, use_normals=False
                )
                input_x = None
            
            input_pos = torch.tensor(points, dtype=torch.float)
            
            # 4. Store GT mesh data
            mesh_pos = torch.tensor(mesh.vertices, dtype=torch.float)
            mesh_faces = torch.tensor(mesh.faces, dtype=torch.long)
            mesh_edge_index = mesh_to_edge_index(mesh)
            
            # 5. Create Data object
            file_id = osp.splitext(osp.basename(mesh_path))[0]
            
            data = Data(
                # Input point cloud
                x=input_x,           # [N_in, 3] normals
                pos=input_pos,       # [N_in, 3] sampled points
                
                # GT mesh
                mesh_pos=mesh_pos,           # [N_mesh, 3] mesh vertices
                mesh_faces=mesh_faces,       # [F, 3] mesh faces
                mesh_edge_index=mesh_edge_index,  # [2, E] mesh edges
                
                # Metadata
                id=file_id,
                has_pointcloud=False  # Always sampled from mesh
            )
            
            if self.transform is not None:
                data = self.transform(data)
            
            return data
            
        except Exception as e:
            print(f"Error loading {mesh_path}: {e}")
            # Return dummy data to avoid breaking DataLoader
            dummy_pos = torch.zeros((self.num_points, 3), dtype=torch.float)
            dummy_x = torch.zeros((self.num_points, 3), dtype=torch.float) if self.use_normals else None
            
            return Data(
                x=dummy_x,
                pos=dummy_pos,
                mesh_pos=dummy_pos.clone(),
                mesh_faces=torch.zeros((1, 3), dtype=torch.long),
                mesh_edge_index=torch.zeros((2, 0), dtype=torch.long),
                id="invalid",
                has_pointcloud=False
            )


# Dataset factory
def get_dataset(name, root, **kwargs):
    """
    Factory function to get dataset by name
    
    Args:
        name: 'buildingnet' or 'objaverse'
        root: dataset root directory
        **kwargs: additional dataset-specific arguments
    
    Returns:
        dataset: Dataset instance
    """
    dataset_dict = {
        "buildingnet": BuildingNet,
        "objaverse": Objaverse,
        "shapenet": ShapeNet,
    }
    
    if name.lower() not in dataset_dict:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(dataset_dict.keys())}")
    
    return dataset_dict[name.lower()](root, **kwargs)


# Example usage
if __name__ == "__main__":
    from torch_geometric.loader import DataLoader
    
    # BuildingNet example
    print("Loading BuildingNet...")
    building_dataset = get_dataset(
        'buildingnet',
        root='./data/BuildingNet',
        split='train',
        num_points=2048,
        use_mesh_gt=True,
        normalize=True
    )
    
    print(f"BuildingNet size: {len(building_dataset)}")
    
    # Load one sample
    sample = building_dataset[0]
    print(f"\nBuildingNet sample:")
    print(f"  Input points: {sample.pos.shape}")
    print(f"  Input features: {sample.x.shape if sample.x is not None else None}")
    print(f"  Mesh vertices: {sample.mesh_pos.shape}")
    print(f"  Mesh faces: {sample.mesh_faces.shape}")
    print(f"  Mesh edges: {sample.mesh_edge_index.shape}")
    print(f"  Has point cloud: {sample.has_pointcloud}")
    print(f"  Model name: {sample.model_name}")
    
    # ShapeNet example
    print("\n" + "="*50)
    print("Loading ShapeNet...")
    shapenet_dataset = get_dataset(
        'shapenet',
        root='./data/ShapeNetCore.v2',
        categories=['02691156', '03001627'],  # airplane, chair
        split='train',
        num_points=2048,
        normalize=True,
        use_normals=True
    )
    
    print(f"ShapeNet size: {len(shapenet_dataset)}")
    
    # Load one sample
    sample = shapenet_dataset[0]
    print(f"\nShapeNet sample:")
    print(f"  Input points: {sample.pos.shape}")
    print(f"  Input features: {sample.x.shape if sample.x is not None else None}")
    print(f"  Mesh vertices: {sample.mesh_pos.shape}")
    print(f"  Mesh faces: {sample.mesh_faces.shape}")
    print(f"  Mesh edges: {sample.mesh_edge_index.shape}")
    print(f"  Category: {sample.category}")
    print(f"  Synset ID: {sample.synset_id}")
    print(f"  Model ID: {sample.model_id}")
    
    # Objaverse example
    print("\n" + "="*50)
    print("Loading Objaverse...")
    objaverse_dataset = get_dataset(
        'objaverse',
        root='./data/Objaverse',
        num_points=2048,
        normalize=True,
        use_normals=True
    )
    
    print(f"Objaverse size: {len(objaverse_dataset)}")
    
    # Load one sample
    sample = objaverse_dataset[0]
    print(f"\nObjaverse sample:")
    print(f"  Input points: {sample.pos.shape}")
    print(f"  Input features: {sample.x.shape if sample.x is not None else None}")
    print(f"  Mesh vertices: {sample.mesh_pos.shape}")
    print(f"  Mesh faces: {sample.mesh_faces.shape}")
    print(f"  Mesh edges: {sample.mesh_edge_index.shape}")
    print(f"  ID: {sample.id}")
    
    # DataLoader example
    print("\n" + "="*50)
    print("Testing DataLoader...")
    loader = DataLoader(building_dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    
    print(f"\nBatch info:")
    print(f"  Batch size: {batch.num_graphs}")
    print(f"  Total input points: {batch.pos.shape}")
    print(f"  Batch assignment: {batch.batch.shape}")
